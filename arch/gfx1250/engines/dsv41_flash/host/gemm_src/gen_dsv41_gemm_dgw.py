#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""gen_dgw.py - dense MXFP8 GEMM for DeepSeek-V4.1-Flash decode (gfx1250), wave split-K only (MoE ksp style).

ABI: plasm dsv41_gemm_kargs (216 B), as gen_dg.py: x, xs, wp, ws, y, M, N, Kp, ldy, groups, out_bf16, x_g, xs_g,
wp_g, ws_g, y_g, kslices, ldx, epi. N, Kp, G compile-time; weights in plasm's planar layout (see gen_dg.py).

Work split (no cross-workgroup split-K, so no atomics and no y round trip):
- workgroup_item = (group g, n-tile of NT x 16 cols) over all of K. Persistent: workgroup w runs workgroup_items
  w, w + GRID, ...
- block = KG waves. Wave kg owns k-steps kg KSW .. kg KSW + KSW - 1 (KSW = KS / KG) and all 16 MW rows. It streams
  its k-steps through a private LDS ring of NS slots; a slot = the X tile (16 MW rows x 128 B, pitch 144: TDM pad)
  + the NT W tiles of one k-step (2 TDM ops a slot, <= 10 in flight). No barrier in the k loop.
- Per k-step: W B operands (NT x 16 VGPRs) once, then for each row tile its X A operand (3-buffer ring) and NT
  WMMA 16x16x128. X scales: a 3-step VGPR ring of global loads; W scales: per workgroup_item.
- End of a workgroup_item: every wave writes the row tiles it does not own (owner of row tile r = r % KG) to
  LDS (two areas by workgroup_item parity), one barrier, each owner adds them and runs the epilogue of its rows.
- EPI 0: plain f32 stores (y = X W^T). EPI 1 PUSH, 2 MXFP8 (plasm Dsv41GemmEpi, as gen_dg.py; zero_after
  holds trivially: y is never written).

usage: python3 gen_dgw.py N=5120 KP=2048 [G=1] [NT=2] [KG=4] [NS=3] [MW=6] [EPI=0] [GRID=0 (= workgroup_items)]
       [XCD=0] [OUT=dgw.s] [SYM=k_dgw]
"""

import struct
import sys

import numpy as np

P = {"N": 5120, "KP": 2048, "G": 1, "NT": 2, "KG": 4, "NS": 3, "MW": 6, "MM": 96, "EPI": 0, "GRID": 0, "XCD": 0,
     "OUT": "dgw.s", "SYM": "k_dgw", "DBG": 0, "WTH": "NT", "STAMP": 0, "PREF": 0, "OWN": 2, "TD2": 1, "PRE": 28, "CM": 1, "CN": 1, "OV": 0, "XS": 0, "RG": 1, "WSR": 0, "PST": 0}
for a in sys.argv[1:]:
    k, v = a.split("=", 1)
    P[k] = v if k in ("OUT", "SYM", "WTH") else int(v)
N, KP, G, NT, KG, NS, MW, EPI, DBG, SYM = (P[k] for k in ("N", "KP", "G", "NT", "KG", "NS", "MW", "EPI", "DBG",
                                                           "SYM"))
# DBG (timing, wrong results): 2 no W TDM, 4 no X TDM, 8 no WMMA, 16 no output, 64 empty kernel
KS = KP // 128
KB = KP // 32
assert KS % KG == 0, (KS, KG)
KSW = KS // KG
NTL = N // (16 * NT)
RG = P["RG"]  # row groups: KG x RG waves; wave (kg, rg) owns rows rg 16 MW .. of the workgroup_item, the RG waves
# of one k-group share the W tiles of a slot (each loads NT / RG of them); a workgroup barrier every k-step
assert NT % RG == 0, (NT, RG)
NTR = NT // RG  # W tiles a wave loads
assert P["MM"] % (16 * MW * RG) == 0
MTL = P["MM"] // (16 * MW * RG)  # m-tiles (of RG MW row tiles)
NI = G * NTL * MTL  # workgroup_items: (g, nt, mt), mt fastest
GRID = P["GRID"] or NI
assert N % (16 * NT) == 0 and NT in (1, 2, 4) and EPI in (0, 1, 2) and (EPI != 2 or NT % 2 == 0)
NJ = max(1, NT // 2)
TILEW = 2048
XP = 144
XT = 16 * MW * XP  # X tile of a slot
SLOT = RG * XT + NT * TILEW  # [rg][X tile] + [NT][W tile]
RING = NS * SLOT
RB = KG * RING
REDG = MW * KG * NT * 1024 if KG > 1 or RG == 1 else 0  # reduction area of a row group (one parity)
RED = RG * REDG
NPAR = 1 if RG > 1 and P["GRID"] in (0, NI) and not P["OV"] and not P["XS"] else 2  # one workgroup_item a workgroup: one area
PST = P["PST"] and EPI == 1  # PUSH through LDS: bf16 rows of the workgroup_item in a [rows][NT 32 B] tile, then whole
# lines in 16 B stores to the 4 destinations (a far store of 4 B costs a CU about as long as one of 128 B)
PITCH = NT * 32
STG = RB + NPAR * RED  # staging tile
NPC = RG * 16 * MW * 2 * NT  # 16 B pieces of the tile
LDS = STG + (RG * 16 * MW * PITCH if PST else 0)
assert LDS <= 320 * 1024, LDS
assert REDG <= 65536  # reduction ds offsets
# RG > 1: a k-group's ring = X rings [RG][NS][XT] + the W ring [NS][NT][2 KB] (ds offsets stay small)
XS_, WS_ = (SLOT, SLOT) if RG == 1 else (XT, NT * TILEW)  # slot strides of the X and W reads
assert (NS - 1) * max(XS_, WS_) + XT + NT * TILEW <= 65535  # ds offset field
assert 2 * min(NS, KSW) <= 10  # TDM ops in flight per wave
XD = 3  # X scale ring depth (k-steps)
# MC: 1D workgroup cluster of CL = CM x CN (position p: pm = p % CM, pn = p // CM). TDM multicast: the CM members
# of one n-tile share W (m-tiles mt0 .. mt0 + CM - 1), the CN members of one m-tile share X (n-tiles nt0 ..). Every
# member issues the identical load; cluster barrier before the first load, before every ring refill (a peer's copy
# of the slot must be consumed) and at the end. One workgroup_item a workgroup. CM > 1: every m-tile must have rows
# (M > 16 MW (MTL - 1)): members never skip, so that all run the same barriers.
CM, CN = P["CM"], P["CN"]
CL = CM * CN
MC = CL > 1
assert not (MC and RG > 1)
if MC:
    assert CL in (2, 4) and MTL % CM == 0 and NTL % CN == 0 and GRID == NI and NI % CL == 0, (CM, CN, MTL, NTL)
NCL = NI // CL if MC else 0

# VGPRs
VL15, VH, VXA, VWL, VOUT, VRED = 2, 3, 4, 6, 7, 8
VACC = 16
VXB = VACC + MW * NT * 8  # 3 X A-operand buffers
VWB = VXB + 48
VXS = VWB + 16 * NT  # X scales [XD][MW]
VWS = VXS + XD * MW  # W scales [NJ][KSW]
WSR = P["WSR"]  # W scales in an XD-step VGPR ring (loaded with the X scales) instead of all KSW a workgroup_item
WD = XD if WSR else KSW
VXSR = VWS + NJ * WD  # per row tile: clamped row * ldxs
NV = VXSR + MW
assert NV <= 256, NV
assert -(-(KG * RG) // 4) * (-(-NV // 16) * 16) <= 1024, (KG, RG, NV)  # the workgroup must fit one CU
assert not (P["OV"] and (MC or CM > 1))  # cluster members must issue in lockstep (cbar in issue)
CUR = ("s19", "s22", "s23")  # free karg slots (N, groups, out_bf16: compile-time) hold nt, g, m-base of one workgroup_item
OV = P["OV"]  # issue the next workgroup_item's TDM burst + scale loads before this one's reduction and epilogue
XS = P["XS"]  # stream: refill freed ring slots with the next workgroup_item's k-steps inside the k loop
if XS:
    OV = 1
    assert RG == 1
    assert KSW % NS == 0 and NS <= KSW, (KSW, NS)  # step j of every workgroup_item sits in slot j % NS
VET, VEE = VXB, (VXS if OV else VXSR)  # epilogue temporaries (OV: the next workgroup_item's scales stay live)

out = []


def e(s):
    out.append("\t" + s)


def lab(s):
    out.append(s + ":")


def divc(dst, src, d, tmp, rng):
    """dst = src / d for 0 <= src <= rng (scalar), via multiply-shift checked exhaustively."""
    if d == 1:
        e(f"s_mov_b32 {dst}, {src}")
        return
    if d & (d - 1) == 0:
        e(f"s_lshr_b32 {dst}, {src}, {d.bit_length() - 1}")
        return
    for s in range(8, 32):
        m = -(-(1 << s) // d)
        if m < (1 << 16) and all((x * m) >> s == x // d for x in range(rng + 1)):
            break
    else:
        raise ValueError(d)
    e(f"s_mul_i32 {tmp}, {src}, {m}")
    e(f"s_lshr_b32 {dst}, {tmp}, {s}")


def addr64(dst, base, off_sgpr):
    e(f"s_add_co_u32 {dst[0]}, {base[0]}, {off_sgpr}")
    e(f"s_add_co_ci_u32 {dst[1]}, {base[1]}, 0")


def barrier():
    e("s_barrier_signal -1")
    e("s_barrier_wait -1")


# STAMP: per wave 32 u32 at epi.add2 + (workgroup KG + wave) 128: realtime (100 MHz) at events; word 31 = HW_ID1.
# events: 0 entry, 1 kargs, 2 workgroup_item, 3 first TDM issued, 4 + s data of step s, 14 loop end,
# 15 after the reduction barrier, 16 epilogue issued, 17 stores done
ST = P["STAMP"]
EV_ITEM, EV_ISS, EV_STEP, EV_LOOP, EV_BAR, EV_EPI, EV_END = 2, 3, 4, 14, 15, 16, 17
# kept in lane ev of v5, stored once at the end (lane address in v12)


# STAMP=1: wave 0 of each workgroup, steps 0 and last only; STAMP=2: every wave and step (the realtime message
# round trip is slow under load: STAMP=2 adds microseconds)
_sn = [0]


def stamp(ev):
    if not ST:
        return
    if ST == 1 and EV_STEP < ev < EV_STEP + KSW - 1:
        return
    if ST == 1:
        _sn[0] += 1
        e("s_cmp_eq_u32 s3, 0")
        e(f"s_cbranch_scc0 .Lst{_sn[0]}")
    e("s_sendmsg_rtn_b64 s[62:63], sendmsg(MSG_RTN_GET_REALTIME)")
    e("s_wait_kmcnt 0x0")
    e(f"v_writelane_b32 v5, s62, {ev}")
    if ST == 1:
        lab(f".Lst{_sn[0]}")


# ------------------------------------------------------------------ prologue
out.append('\t.amdgcn_target "amdgcn-amd-amdhsa--gfx1250"')
out.append(f"\t.text\n\t.globl\t{SYM}\n\t.p2align\t8\n\t.type\t{SYM},@function")
lab(SYM)
if ST:  # s[98:99]: free until the kargs are in (the EPI load writes s[64:79])
    e("s_sendmsg_rtn_b64 s[98:99], sendmsg(MSG_RTN_GET_REALTIME)")
if P.get("PREF"):  # prefetch PREF x 2 KB of the kernel's instructions (the instruction cache is cold a dispatch)
    e("s_getpc_b64 s[96:97]")
    for j in range(P["PREF"]):
        e(f"s_prefetch_inst s[96:97], {j * 0x800:#x}, null, 31")
if DBG & 64:  # empty kernel (launch floor)
    e("s_endpgm")
PRE = P["PRE"]  # kargs 0x0.. preloaded by the CP into s[2:2+PRE] (krun's kernarg arena is executable)
assert PRE in (0, 28), PRE
if PRE:  # same layout as the s_loads below: karg dword i -> s(8 + i); copy high to low (targets above sources)
    for i in range(PRE - 2, -1, -2):
        e(f"s_mov_b64 s[{8 + i}:{9 + i}], s[{2 + i}:{3 + i}]")
else:
    e("s_load_b512 s[8:23], s[0:1], 0x0")  # x xs wp ws y M N Kp ldy groups out_bf16
    e("s_load_b256 s[24:31], s[0:1], 0x40")  # x_g xs_g wp_g ws_g
    e("s_load_b128 s[32:35], s[0:1], 0x60")  # y_g kslices ldx
if EPI:
    if P["PRE"]:  # not waited for until the epilogue: skip s[64:67] (mode zero cnt, unused), TD2's W set writes it
        e("s_load_b256 s[68:75], s[0:1], 0x80")  # dst0..3
        e("s_load_b128 s[76:79], s[0:1], 0xa0")  # add2 n_dst dst_ld
    else:
        e("s_load_b512 s[64:79], s[0:1], 0x70")  # mode zero cnt dst0..3 add2 n_dst dst_ld
    e("s_load_b256 s[56:63], s[0:1], 0xb0")  # q qs q_ld qs_ld rot
e("v_and_b32 v0, 0x3ff, v0")
e("v_lshrrev_b32 v1, 5, v0")
e("v_readfirstlane_b32 s3, v1")  # wave = k group
if RG > 1:  # wave = rg KG + kg; s2 (preload copied out) = rg
    e(f"s_lshr_b32 s2, s3, {KG.bit_length() - 1}") if KG & (KG - 1) == 0 else divc("s2", "s3", KG, "s96", KG * RG)
    e(f"s_mul_i32 s96, s2, {KG}")
    e("s_sub_co_u32 s3, s3, s96")
e("v_and_b32 v1, 31, v0")
e(f"v_and_b32 v{VL15}, 15, v1")
e(f"v_lshrrev_b32 v{VH}, 4, v1")
if MC:  # clustered dispatch: ttmp9 = cluster id, ttmp6[3:0] = position in the cluster
    MTB = MTL // CM
    e("s_and_b32 s2, ttmp6, 15")  # p
    e(f"s_mul_i32 s4, ttmp9, {CL}")
    e("s_add_co_u32 s4, s4, s2")  # linear workgroup id (stamps)
    e("s_mov_b32 s40, ttmp9")
    if P["XCD"] and NCL % P["XCD"] == 0:  # cluster c on XCD c % XCD (as workgroups): contiguous clusters a XCD
        e(f"s_and_b32 s96, s40, {P['XCD'] - 1}")
        e(f"s_mul_i32 s96, s96, {NCL // P['XCD']}")
        e(f"s_lshr_b32 s40, s40, {P['XCD'].bit_length() - 1}")
        e("s_add_co_u32 s40, s40, s96")
    # c = (g NTB + ntb) MTB + mtb -> item = ((c / MTB) CN + pn) MTL + (c % MTB) CM + pm
    divc("s97", "s40", MTB, "s96", NCL)
    e(f"s_mul_i32 s96, s97, {MTB}")
    e("s_sub_co_u32 s96, s40, s96")  # mtb
    e(f"s_mul_i32 s96, s96, {CM}")
    e(f"s_mul_i32 s97, s97, {CN}")
    if CM > 1:
        e(f"s_and_b32 s5, s2, {CM - 1}")  # pm
        e("s_add_co_u32 s96, s96, s5")
        e(f"s_lshr_b32 s5, s2, {CM.bit_length() - 1}")  # pn
    else:
        e("s_mov_b32 s5, s2")
    e("s_add_co_u32 s97, s97, s5")
    e(f"s_mul_i32 s97, s97, {MTL}")
    e("s_add_co_u32 s40, s97, s96")
else:
    e("s_mov_b32 s40, ttmp9")  # first workgroup_item
    e("s_mov_b32 s4, ttmp9")
if not MC and P["XCD"] and GRID == NI and NI % P["XCD"] == 0:  # workgroup i runs on XCD i % XCD
    e(f"s_and_b32 s96, s40, {P['XCD'] - 1}")
    e(f"s_mul_i32 s96, s96, {NI // P['XCD']}")
    e(f"s_lshr_b32 s40, s40, {P['XCD'].bit_length() - 1}")
    e("s_add_co_u32 s40, s40, s96")
# LDS lane addresses: wave ring base + (W: XT + lane * 16 | X A: l15 * 144 + 16 h)
e(f"s_mul_i32 s96, s3, {RING}")
e(f"v_lshl_add_u32 v{VWL}, v1, 4, s96")
if RG > 1:  # s25, s27 (high halves of x_g, xs_g: unused): this wave's X ring, its W tiles of slot 0
    e(f"s_mul_i32 s97, s2, {NS * XT}")
    e("s_add_co_u32 s25, s96, s97")
    e(f"s_mul_i32 s97, s2, {NTR * TILEW}")
    e(f"s_add_co_u32 s27, s96, {RG * NS * XT}")
    e("s_add_co_u32 s27, s27, s97")
    e(f"v_mad_u32_u24 v{VXA}, v{VL15}, {XP}, s25")
else:
    e(f"v_mad_u32_u24 v{VXA}, v{VL15}, {XP}, s96")
e(f"v_lshl_add_u32 v{VXA}, v{VH}, 4, v{VXA}")
e(f"v_add_nc_u32 v{VWL}, {XT if RG == 1 else RG * NS * XT}, v{VWL}")
e(f"v_lshlrev_b32 v{VRED}, 5, v1")
e(f"v_add_nc_u32 v{VRED}, {RB}, v{VRED}")
if RG > 1 and REDG:
    e(f"s_mul_i32 s97, s2, {REDG}")
    e(f"v_add_nc_u32 v{VRED}, s97, v{VRED}")
if not PRE or ST:  # with preload only the EPI fields are in flight; the epilogue waits for them
    e("s_wait_kmcnt 0x0")
if ST:
    assert KSW <= 10
    e("s_load_b64 s[62:63], s[0:1], 0xa0")  # epi.add2 = stamp buffer
    e("v_mov_b32 v5, 0")
    e("v_writelane_b32 v5, s98, 0")
    e(f"s_mul_i32 s97, s4, {KG}")
    e("s_add_co_u32 s97, s97, s3")
    e("s_lshl_b32 s97, s97, 7")
    e("v_lshl_add_u32 v12, v1, 2, s97")  # + base below (v[12:13] 64-bit)
    e("s_getreg_b32 s97, hwreg(HW_REG_WAVE_HW_ID1)")
    e("v_writelane_b32 v5, s97, 31")
    e("s_wait_kmcnt 0x0")
    e("v_mov_b32 v13, s63")
    e("v_add_co_u32 v12, vcc_lo, s62, v12")
    e("v_add_co_ci_u32_e32 v13, vcc_lo, 0, v13, vcc_lo")
    stamp(1)
    if ST == 1:  # probes (wave 0): 18 = + a scalar load from device memory (x), 19 = + an untouched kernarg line
        e("s_cmp_eq_u32 s3, 0")
        e("s_cbranch_scc0 .Lprobe")
        e("s_load_b32 s97, s[8:9], 0x0")
        e("s_wait_kmcnt 0x0")
        e("s_sendmsg_rtn_b64 s[62:63], sendmsg(MSG_RTN_GET_REALTIME)")
        e("s_wait_kmcnt 0x0")
        e("v_writelane_b32 v5, s62, 18")
        e("s_load_b32 s97, s[0:1], 0xd4")
        e("s_wait_kmcnt 0x0")
        e("s_sendmsg_rtn_b64 s[62:63], sendmsg(MSG_RTN_GET_REALTIME)")
        e("s_wait_kmcnt 0x0")
        e("v_writelane_b32 v5, s62, 19")
        lab(".Lprobe")
e("s_cmp_eq_u32 s35, 0")
e("s_cselect_b32 s36, s20, s35")  # ldx
e("s_lshr_b32 s37, s36, 5")  # ldxs
e("s_lshl_b32 s38, s21, 2")  # ldy * 4
# TDM group 1 descriptors. W: [o][NT][2 KB] of a slot; X: 16 MW rows (zero-filled past M) x 128 B, LDS pitch 144.
for i, v in enumerate([0, TILEW << 16, NTR << 16, TILEW << 16, NTR, KS * TILEW, 0, 0]):
    e(f"s_mov_b32 s{84 + i}, {v:#x}")
e(f"s_mov_b32 s48, {(1 << 20) | (4 << 22) | (3 << 25):#x}")  # pad: 4 dwords after every 32
e(f"s_mov_b32 s49, {128 << 16:#x}")
e("s_lshl_b32 s50, s18, 16")  # tensor_dim1 (set a workgroup_item)
e(f"s_mov_b32 s51, {128 << 16:#x}")
e(f"s_mov_b32 s52, {16 * MW:#x}")
e("s_mov_b32 s53, s36")  # row stride = ldx
if MC:  # multicast masks (descriptor group 1 dword 0 [15:0]) of position p, from 8-bit tables
    WT = XT_ = 0
    for p_ in range(CL):
        pm, pn = p_ % CM, p_ // CM
        WT |= ((((1 << CM) - 1) << (pn * CM)) if CM > 1 else 0) << (8 * p_)
        XT_ |= (sum(1 << (pm + CM * i) for i in range(CN)) if CN > 1 else 0) << (8 * p_)
    e("s_lshl_b32 s96, s2, 3")
    for tab, reg in ((WT, "s84"), (XT_, "s48")):
        if tab:
            e(f"s_mov_b32 s97, {tab:#x}")
            e("s_lshr_b32 s97, s97, s96")
            e("s_and_b32 s97, s97, 0xff")
            e(f"s_or_b32 {reg}, {reg}, s97")
e("s_mov_b32 s54, 0")
e("s_mov_b32 s55, 0")
e("v_mov_b32 v9, 0")
e("s_mov_b32 s105, 0")  # workgroup_item parity
e(f"s_cmp_ge_u32 s40, {NI}")
e("s_cbranch_scc1 .Lend")

# ------------------------------------------------------------------ workgroup_item loop
lab(".Litem")
stamp(EV_ITEM)


def setup(skip, part="all"):
    if part != "sc":
        setup_tdm(skip, part == "all")
    if part == "sc":
        setup_sc()
    elif part == "all":
        sc_bases()


def setup_tdm(skip, with_sc=False):
    if OV:
        e("s_wait_xcnt 0x0")  # s[96:99]: the second TD2 descriptor set
    divc("s39", "s40", MTL, "s96", NI)  # g NTL + nt
    e(f"s_mul_i32 s96, s39, {MTL}")
    e("s_sub_co_u32 s43, s40, s96")
    e(f"s_mul_i32 s43, s43, {16 * MW * RG}")  # m-base of the workgroup_item
    divc("s42", "s39", NTL, "s96", G * NTL)  # g
    e(f"s_mul_i32 s96, s42, {NTL}")
    e("s_sub_co_u32 s41, s39, s96")  # nt
    if CM == 1:  # (CM > 1: members of a cluster must not skip, see MC)
        e("s_cmp_ge_u32 s43, s18")  # rows all past M: nothing to do (all members of a cluster share the m-tile)
        e(f"s_cbranch_scc1 {skip}")
    if RG > 1:  # this wave's rows; all past M: load (and never store) rows from M - 1 on, as uniform control flow
        e(f"s_mul_i32 s97, s2, {16 * MW}")
        e("s_add_co_u32 s43, s43, s97")
        e("s_sub_co_u32 s97, s18, 1")
        e("s_min_u32 s5, s43, s97")  # X row base
    e(f"s_sub_co_u32 s97, s18, {'s5' if RG > 1 else 's43'}")
    e("s_wait_xcnt 0x0")
    e("s_lshl_b32 s50, s97, 16")  # X tensor_dim1 = M - m-base (zero fill past M)
    if with_sc:
        xs_rows()
    # W base: wp + g wp_g + (nt NT KS + kg KSW) 2 KB ; X base: x + g x_g + kg KSW 128
    e("s_mul_i32 s96, s42, s28")
    addr64(("s6", "s7"), ("s12", "s13"), "s96")
    e(f"s_mul_i32 s96, s41, {NT * KS * TILEW}")
    e(f"s_mul_i32 s97, s3, {KSW * TILEW}")
    e("s_add_co_u32 s96, s96, s97")
    if RG > 1:
        e(f"s_mul_i32 s97, s2, {NTR * KS * TILEW}")
        e("s_add_co_u32 s96, s96, s97")
    addr64(("s6", "s7"), ("s6", "s7"), "s96")
    e("s_mul_i32 s96, s42, s24")
    e(f"s_mul_i32 s97, {'s5' if RG > 1 else 's43'}, s36")
    e("s_add_co_u32 s96, s96, s97")
    addr64(("s103", "s104"), ("s8", "s9"), "s96")
    e(f"s_mul_i32 s96, s3, {KSW * 128}")
    addr64(("s103", "s104"), ("s103", "s104"), "s96")


def xs_rows():
    # X scale row offsets (rows clamped to M - 1; dead rows are masked at the output)
    e("s_sub_co_u32 s97, s18, 1")
    for r in range(MW):
        e(f"v_add_nc_u32 v{VXB}, s43, v{VL15}")
        e(f"v_add_nc_u32 v{VXB}, {16 * r}, v{VXB}")
        e(f"v_min_u32 v{VXB}, s97, v{VXB}")
        e(f"v_mul_u32_u24 v{VXSR + r}, v{VXB}, s37")


def setup_sc():
    xs_rows()
    sc_bases()


def sc_bases():
    # xs base: xs + g xs_g + kg KSW 4 ; ws base: ws + g ws_g + n32_0 KB + kg KSW 4
    e("s_mul_i32 s96, s42, s26")
    addr64(("s92", "s93"), ("s10", "s11"), "s96")
    e(f"s_mul_i32 s96, s3, {KSW * 4}")
    addr64(("s92", "s93"), ("s92", "s93"), "s96")
    e("s_mul_i32 s96, s42, s30")
    addr64(("s94", "s95"), ("s14", "s15"), "s96")
    if NT >= 2:
        e(f"s_mul_i32 s96, s41, {NT // 2 * KB}")
    else:
        e("s_lshr_b32 s96, s41, 1")
        e(f"s_mul_i32 s96, s96, {KB}")
    e(f"s_mul_i32 s97, s3, {KSW * 4}")
    e("s_add_co_u32 s96, s96, s97")
    addr64(("s94", "s95"), ("s94", "s95"), "s96")



def tdm_step(s, burst=False):
    """Issue k-step s (of this wave) into slot s % NS: X tile + NT W tiles. TD2: descriptor set s % 2; in the
    initial burst only the previous step's 2 ops may still hold their SGPRs (xcnt retires in order)."""
    sl = s % NS
    if P["TD2"] and s % 2:
        x, wd = 96, 64
    else:
        x, wd = 44, 80
    if not P["TD2"]:
        e("s_wait_xcnt 0x0")  # the descriptor SGPRs of the previous TDM op
    elif burst:
        if s >= 2:
            e("s_wait_xcnt 0x2")
    else:
        e("s_wait_xcnt 0x0")
    e(f"s_mov_b32 s{x}, 1")
    if RG > 1:
        e(f"s_add_co_u32 s{x + 1}, s25, {sl * XS_}")
    else:
        e(f"s_mul_i32 s{x + 1}, s3, {RING}")
        e(f"s_add_co_u32 s{x + 1}, s{x + 1}, {sl * SLOT}")
    e(f"s_add_co_u32 s{x + 2}, s103, {s * 128}")
    e(f"s_add_co_ci_u32 s{x + 3}, s104, 0")
    e(f"s_bitset1_b32 s{x + 3}, 31")
    if not DBG & 4:
        e(f"tensor_load_to_lds s[{x}:{x + 3}], s[48:55]")
        e("v_nop")  # tdm-context-save-hazard: every tensor instruction is followed by a v_nop
    e(f"s_mov_b32 s{wd}, 1")
    if RG > 1:
        e(f"s_add_co_u32 s{wd + 1}, s27, {sl * WS_}")
    else:
        e(f"s_add_co_u32 s{wd + 1}, s{x + 1}, {XT}")
    e(f"s_add_co_u32 s{wd + 2}, s6, {s * TILEW}")
    e(f"s_add_co_ci_u32 s{wd + 3}, s7, 0")
    e(f"s_bitset1_b32 s{wd + 3}, 31")
    if not DBG & 2:
        e(f"tensor_load_to_lds s[{wd}:{wd + 3}], s[84:91]" + (f" th:TH_LOAD_{P['WTH']}" if P.get("WTH") else ""))
        e("v_nop")


def xs_load(s):
    if WSR:
        for j in range(NJ):
            e(f"global_load_b32 v{VWS + j * XD + s % XD}, v9, s[94:95] offset:{j * KB + s * 4}")
    for r in range(MW):
        e(f"global_load_b32 v{VXS + (s % XD) * MW + r}, v{VXSR + r}, s[92:93] offset:{4 * s}")


_cb = [0]


def cbar():  # cluster barrier, all waves (as plasm's mHC sync_cluster): the first wave signals -3 for the workgroup
    _cb[0] += 1
    out.extend(["\ts_cmp_eq_u32 0, 0", "\ts_barrier_signal_isfirst -1", "\ts_barrier_wait 0xffff",
                f"\ts_cbranch_scc0 .Lcj{_cb[0]}", "\ts_barrier_signal -3", f".Lcj{_cb[0]}:", "\ts_barrier_wait 0xfffd"])


def issue(part="all"):
    if part != "sc":
        if MC:
            cbar()  # every member resident before the first multicast into its LDS
        for s in range(min(NS, KSW)):
            tdm_step(s, burst=True)
            if s == 0:
                stamp(20)  # first TDM pair issued
        stamp(EV_ISS)
    if part == "tdm":
        return
    e("s_wait_alu depctr_va_vdst(0)")
    for j in range(NJ if not WSR else 0):
        for s in range(KSW):
            e(f"global_load_b32 v{VWS + j * KSW + s}, v9, s[94:95] offset:{j * KB + s * 4}")
    for s in range(min(XD, KSW)):
        xs_load(s)


setup(".Lnext")
issue()
lab(".Lbody")


def xa_load(sl, r, b):
    for i in range(4):  # A layout: v + 4i <- k 32 i + 16 h .. + 15 of row l15
        v = VXB + 16 * b + 4 * i
        e(f"ds_load_b128 v[{v}:{v + 3}], v{VXA} offset:{sl * XS_ + r * 16 * XP + 32 * i}")


for s in range(KSW):
    sl = s % NS
    issued = min(KSW, s + NS) if RG == 1 else min(KSW, NS + max(s - 1, 0))
    if XS and s > KSW - NS:  # with a next workgroup_item its first steps are in flight behind this one
        e(f"s_cmp_lt_u32 s40, {NI}")
        e(f"s_cbranch_scc1 .Lwx_{s}")
        e(f"s_wait_tensorcnt {2 * (issued - s - 1):#x}")
        lab(f".Lwx_{s}")
        e(f"s_wait_tensorcnt {2 * (NS - 1):#x}")
    else:
        e(f"s_wait_tensorcnt {2 * (issued - s - 1):#x}")
    if RG > 1:  # every wave's part of slot s is in; every wave is done with slot s - 1: refill it
        barrier()
        if s >= 1 and s - 1 + NS < KSW:
            tdm_step(s - 1 + NS)
    stamp(EV_STEP + s)
    e("s_wait_alu depctr_va_vdst(0)")  # WAR: W B operands, X scale slot (s - 1) % XD of the last step's WMMAs
    if 0 < s and s + XD - 1 < KSW:
        xs_load(s + XD - 1)
    nxs = min(KSW, s + XD) - s - 1  # X scale steps loaded after this one
    for t in range(NT):
        for q in range(4):  # B layout = A layout: plane q of the planar tile
            e(f"ds_load_b128 v[{VWB + 16 * t + 4 * q}:{VWB + 16 * t + 4 * q + 3}], v{VWL} "
              f"offset:{sl * WS_ + t * TILEW + 512 * q}")
    xa_load(sl, 0, 0)
    if MW > 1:
        xa_load(sl, 1, 1)
    for r in range(MW):
        e(f"s_wait_dscnt {4 if r + 1 < MW else 0:#x}")
        if r == 0:
            e(f"s_wait_loadcnt {(MW + (NJ if WSR else 0)) * nxs:#x}")
        for t in range(NT):
            d = VACC + 8 * (r * NT + t)
            cin = "0" if s == 0 else f"v[{d}:{d + 7}]"
            if not DBG & 8:
                e(f"v_wmma_scale_f32_16x16x128_f8f6f4 v[{d}:{d + 7}], v[{VXB + 16 * (r % 3)}:{VXB + 16 * (r % 3) + 15}], "
                  f"v[{VWB + 16 * t}:{VWB + 16 * t + 15}], {cin}, v{VXS + (s % XD) * MW + r}, "
                  f"v{VWS + (t // 2) * WD + (s % XD if WSR else s)}")
        if r + 2 < MW:
            e(f"s_wait_alu depctr_va_vdst({NT})")  # WAR: buffer (r + 2) % 3 = the one of row tile r - 1
            xa_load(sl, r + 2, (r + 2) % 3)
    if RG == 1 and s + NS < KSW:  # every ds_load of this slot is done (dscnt 0 above)
        if MC:
            cbar()  # ... in every member that receives the multicast refill
        tdm_step(s + NS)
    elif RG == 1 and XS:  # stream the next workgroup_item's step s + NS - KSW into this slot
        if s == KSW - NS:
            for c_, r_ in zip(CUR, ("s41", "s42", "s43")):
                e(f"s_mov_b32 {c_}, {r_}")
            lab(".Lxs_loop")
            e(f"s_add_co_u32 s40, s40, {GRID}")
            e(f"s_cmp_ge_u32 s40, {NI}")
            e(f"s_cbranch_scc1 .Lxs_{s}")
            setup_tdm(".Lxs_loop")  # a workgroup_item with no rows below M: try the next
        else:
            e(f"s_cmp_lt_u32 s40, {NI}")
            e(f"s_cbranch_scc0 .Lxs_{s}")
        tdm_step(s + NS - KSW)
        lab(f".Lxs_{s}")
for _ in range(4):
    e("v_nop")
e("s_wait_alu depctr_va_vdst(0)")
stamp(EV_LOOP)
def ov_block():
  if XS:  # the next workgroup_item (if any) is set up and its TDM steps issued: its scales now
      e(f"s_cmp_ge_u32 s40, {NI}")
      e("s_cbranch_scc1 .Lpf_none")
      setup_sc()
      issue("sc")
      e("s_branch .Lpf_swap")
  if OV and not XS:  # this wave's ring is consumed (dscnt 0 in its last step): fill it with the next workgroup_item
      for c_, r_ in zip(CUR, ("s41", "s42", "s43")):
          e(f"s_mov_b32 {c_}, {r_}")
      lab(".Lpf_loop")
      e(f"s_add_co_u32 s40, s40, {GRID}")
      e(f"s_cmp_ge_u32 s40, {NI}")
      e("s_cbranch_scc1 .Lpf_none")
      setup(".Lpf_loop")  # a workgroup_item with no rows below M: try the next
      issue()
  if OV:
      lab(".Lpf_swap")
      e("s_wait_xcnt 0x0")  # TD2's second descriptor set is s[96:99]: temporaries of the reduction and epilogue
      for c_, r_ in zip(CUR, ("s41", "s42", "s43")):  # swap: next workgroup_item -> CUR, this one -> s41..s43
          e(f"s_mov_b32 s5, {r_}")
          e(f"s_mov_b32 {r_}, {c_}")
          e(f"s_mov_b32 {c_}, s5")
      e("s_branch .Lpf_done")
      lab(".Lpf_none")
      for c_, r_ in zip(CUR, ("s41", "s42", "s43")):
          e(f"s_mov_b32 {r_}, {c_}")
      lab(".Lpf_done")



if RG == 1:
    ov_block()
# ------------------------------------------------------------------ reduction across the k-group waves
# units of ownership: OWN=1 (row tile, group of GT tiles; GT = 2 for MXFP8's 32-column blocks), owner u % KG;
# OWN=0 whole row tiles, owner r % KG
GT = (2 if EPI == 2 else 1) if P["OWN"] == 1 else NT


def rown(r, v):  # OWN=2: owner of accumulator row v of row tile r
    return ((r * 8 + v) * KG) // (MW * 8)

def runs(vs):
    """Split ascending rows (of one row tile) into aligned pieces of 4 / 2 / 1 for b128 / b64 / b32."""
    out_, i = [], 0
    while i < len(vs):
        for n in (4, 2, 1):
            if vs[i] % n == 0 and vs[i:i + n] == list(range(vs[i], vs[i] + n)):
                out_.append((vs[i], n))
                i += n
                break
    return out_

NU = NT // GT
UNITS = [(r, j) for r in range(MW) for j in range(NU)]


def owner(u):
    return u % KG if P["OWN"] == 1 else UNITS[u][0] % KG


def redoff(u, w, tt):
    return ((u * KG + w) * GT + tt) * 1024
# area of parity p: RB + p RED + ((r KG + w) NT + t) KB_ + lane 32 + 16 hh
e(f"s_mul_i32 s96, s105, {RED}")
e(f"v_add_nc_u32 v10, s96, v{VRED}")
if KG > 1:
    for w in range(KG):  # this wave = w (uniform branch)
        e(f"s_cmp_eq_u32 s3, {w}")
        e(f"s_cbranch_scc0 .Lrs_{w}")
        if P["OWN"] == 2:
            for r in range(MW):
                vs = [v for v in range(8) if rown(r, v) != w]
                for tt in range(NT):
                    for v0, n in runs(vs):
                        a0 = VACC + 8 * (r * NT + tt) + v0
                        sfx = {4: "b128", 2: "b64", 1: "b32"}[n]
                        reg = f"v[{a0}:{a0 + n - 1}]" if n > 1 else f"v{a0}"
                        e(f"ds_store_{sfx} v10, {reg} offset:{((r * KG + w) * NT + tt) * 1024 + 4 * v0}")
        for u, (r, j) in enumerate(UNITS if P["OWN"] != 2 else ()):
            if owner(u) == w:
                continue
            for tt in range(GT):
                for hh in range(2):
                    a0 = VACC + 8 * (r * NT + j * GT + tt) + 4 * hh
                    e(f"ds_store_b128 v10, v[{a0}:{a0 + 3}] offset:{redoff(u, w, tt) + 16 * hh}")
        lab(f".Lrs_{w}")
    e("s_wait_dscnt 0x0")
    barrier()
elif RG > 1 and OV:
    barrier()  # every wave is done with the ring
if RG > 1:
    ov_block()
stamp(EV_BAR)

# ------------------------------------------------------------------ epilogue (owned row tiles)
F1E4 = struct.unpack("<I", struct.pack("<f", 1e-4))[0]
F1_448 = struct.unpack("<I", struct.pack("<f", np.float32(1.0) / np.float32(448.0)))[0]


def rowmask(v, dst):
    """dst = lanes whose row m0 + v + 8h is < M (0xffff per valid half)."""
    e(f"s_add_co_u32 s97, s5, {v}")
    e("s_cmp_lt_u32 s97, s18")
    e("s_cselect_b32 s98, 0xffff, 0")
    e("s_add_co_u32 s97, s97, 8")
    e("s_cmp_lt_u32 s97, s18")
    e("s_cselect_b32 s99, 0xffff0000, 0")
    e(f"s_or_b32 {dst}, s98, s99")


def interleave(progs):
    """Round-robin the rows' programs (lists of units; a unit is a string or a list kept together)."""
    n = max(len(p) for p in progs)
    for i in range(n):
        for p in progs:
            if i < len(p):
                u = p[i]
                for s in (u if isinstance(u, list) else [u]):
                    e(s)


def epilogue(acc, tag, t0=0, nt=NT, rows=tuple(range(8)), r=0):
    """Plasm's epilogue (or plain f32 stores) for rows m0 .. m0 + 15 (m0 in s5) from accumulators acc (D layout:
    tile t, VGPR v = row v + 8h, lane col l15). Rows of a batch are interleaved stage by stage."""
    t = iter(range(VET, VEE))
    vrb = next(t)
    e("s_wait_xcnt 0x0")
    e(f"v_lshl_add_u32 v{vrb}, v{VH}, 3, s5")  # m0 + 8h
    if EPI == 0:  # y + (g y_g + nt NT 16) 4 + ((m0 + 8h + v) ldy + l15) 4
        e("s_mul_i32 s96, s42, s32")
        e(f"s_mul_i32 s97, s41, {NT * 16 + 0}")
        if t0:
            e(f"s_add_co_u32 s97, s97, {16 * t0}")
        e("s_add_co_u32 s96, s96, s97")
        e("s_lshl_b32 s96, s96, 2")
        addr64(("s98", "s99"), ("s16", "s17"), "s96")
        vo = [next(t) for _ in range(8)]  # one address VGPR a row: no s_wait_xcnt between rows
        e(f"v_mad_u32_u24 v{vo[0]}, v{vrb}, s21, v{VL15}")
        e(f"v_lshlrev_b32 v{vo[0]}, 2, v{vo[0]}")
        for v in rows:
            if v:
                e(f"s_mul_i32 s97, s38, {v}")
                e(f"v_add_nc_u32 v{vo[v]}, s97, v{vo[0]}")
        e("s_wait_alu depctr_va_vdst(0)")
        for v in (rows if not DBG & 16 else ()):
            e(f"s_add_co_u32 s97, s5, {v}")
            e("s_cmp_ge_u32 s97, s18")
            e(f"s_cbranch_scc1 .Lo_{tag}")
            e("s_mov_b32 s102, 0xffff")
            e("s_add_co_u32 s97, s97, 8")
            e("s_cmp_lt_u32 s97, s18")
            e("s_cselect_b32 s101, 0xffff0000, 0")
            e("s_or_b32 exec_lo, s102, s101")
            for tt in range(nt):
                e(f"global_store_b32 v{vo[v]}, v{acc + 8 * tt + v}, s[98:99] offset:{64 * tt}")
        lab(f".Lo_{tag}")
        e("s_mov_b32 exec_lo, -1")
        return
    e(f"s_mul_i32 s100, s42, {N}")
    e(f"s_mul_i32 s97, s41, {NT * 16}")
    if t0:
        e(f"s_add_co_u32 s97, s97, {16 * t0}")
    e("s_add_co_u32 s100, s100, s97")  # gc: global output column of the n-tile
    e("s_lshr_b32 s101, s100, 5")
    e("s_wait_kmcnt 0x0")
    NK = nt // 2
    if EPI == 2:
        qsv = [next(t) for _ in range(8)]  # row v's NK scale bytes, packed into one store
        qso = [next(t) for _ in range(8)]
    left = VEE - next(t)
    base = VEE - left
    per = 1 + 2 * nt if EPI == 1 else 11
    B = next(b for b in (8, 4, 2, 1) if b * per <= left)
    nop = [] if B >= 4 else ["s_nop 1"]

    def slot(b, i):
        return base + b * per + i

    def dppu(dst, src, ctl):
        return nop + [f"v_mov_b32_dpp v{dst}, v{src} {ctl} row_mask:0xf bank_mask:0xf"]

    def stores(rows, emit_row):
        e("s_wait_alu depctr_va_vdst(0)")
        for b, v in enumerate(rows):
            rowmask(v, "s102")
            emit_row(b, v)
        e("s_mov_b32 exec_lo, -1")

    if PST:  # bf16 of row 16 r + v + 8h (+ rg 16 MW), column (t0 + tt) 16 + l15 -> staging tile
        e(f"v_mul_u32_u24 v{vrb}, {8 * PITCH}, v{VH}")
        e(f"v_lshl_add_u32 v{vrb}, v{VL15}, 1, v{vrb}")
        if RG > 1:
            e(f"s_mul_i32 s97, s2, {16 * MW * PITCH}")
            e(f"v_add_nc_u32 v{vrb}, s97, v{vrb}")
        e(f"v_add_nc_u32 v{vrb}, {STG:#x}, v{vrb}")
        for r0 in range(0, len(rows), B):
            rb = list(rows[r0:r0 + B])
            progs = []
            for b, v in enumerate(rb):
                h = [slot(b, 1 + tt) for tt in range(nt)]
                pr = []
                for tt in range(nt):
                    x = acc + 8 * tt + v
                    pr += [f"v_bfe_u32 v{h[tt]}, v{x}, 16, 1", f"v_add3_u32 v{h[tt]}, v{x}, 0x7fff, v{h[tt]}",
                           f"v_lshrrev_b32 v{h[tt]}, 16, v{h[tt]}",
                           [f"v_cmp_eq_u32 vcc_lo, 0x8000, v{h[tt]}",
                            f"v_cndmask_b32_e64 v{h[tt]}, v{h[tt]}, 0, vcc_lo"]]  # -0.0 -> +0.0
                progs.append(pr)
            interleave(progs)
            e("s_wait_alu depctr_va_vdst(0)")
            for b, v in enumerate(rb):
                for tt in range(nt):
                    e(f"ds_store_b16 v{vrb}, v{slot(b, 1 + tt)} offset:{(16 * r + v) * PITCH + 32 * (t0 + tt)}")
        return
    if EPI == 1:
        for r0 in range(0, len(rows), B):
            rb = list(rows[r0:r0 + B])
            e("s_wait_xcnt 0x0")
            progs = []
            for b, v in enumerate(rb):
                voff = slot(b, 0)
                h = [slot(b, 1 + tt) for tt in range(nt)]
                w = [slot(b, 1 + nt + tt) for tt in range(nt)]
                pr = [f"v_add_nc_u32 v{voff}, {v}, v{vrb}", f"v_mad_u32_u24 v{voff}, v{voff}, s79, v{VL15}",
                      f"v_add_nc_u32 v{voff}, s100, v{voff}", f"v_lshlrev_b32 v{voff}, 1, v{voff}"]
                for tt in range(nt):
                    x = acc + 8 * tt + v
                    pr += [f"v_bfe_u32 v{h[tt]}, v{x}, 16, 1", f"v_add3_u32 v{h[tt]}, v{x}, 0x7fff, v{h[tt]}",
                           f"v_lshrrev_b32 v{h[tt]}, 16, v{h[tt]}",
                           [f"v_cmp_eq_u32 vcc_lo, 0x8000, v{h[tt]}",
                            f"v_cndmask_b32_e64 v{h[tt]}, v{h[tt]}, 0, vcc_lo"],  # -0.0 -> +0.0
                           dppu(w[tt], h[tt], "quad_perm:[1,0,3,2]"),
                           f"v_lshl_or_b32 v{w[tt]}, v{w[tt]}, 16, v{h[tt]}"]
                progs.append(pr)
            interleave(progs)

            def row_push(b, v):
                e("s_and_b32 exec_lo, s102, 0x55555555")
                for tt in range(nt):
                    for r in range(4):
                        e(f"global_store_b32 v{slot(b, 0)}, v{slot(b, 1 + nt + tt)}, s[{68 + 2 * r}:{69 + 2 * r}] "
                          f"offset:{32 * tt} scope:SCOPE_SYS")
            stores(rb, row_push)
        return

    def mx_prog(b, v, k):
        voff, voff2, ta, tb, m, i, ex, qa, qb, p, pa = (slot(b, j) for j in range(11))
        A, Bv = acc + 8 * (2 * k) + v, acc + 8 * (2 * k + 1) + v
        pr = [f"v_add_nc_u32 v{m}, {v}, v{vrb}", f"v_mad_u32_u24 v{voff}, v{m}, s60, v{VL15}",
              f"v_mul_u32_u24 v{voff2}, v{m}, s61", f"v_add_nc_u32 v{voff}, s100, v{voff}",
              f"v_add_nc_u32 v{voff2}, s101, v{voff2}",
              f"v_bfe_u32 v{ta}, v{A}, 16, 1", f"v_bfe_u32 v{tb}, v{Bv}, 16, 1",
              f"v_add3_u32 v{ta}, v{A}, 0x7fff, v{ta}", f"v_add3_u32 v{tb}, v{Bv}, 0x7fff, v{tb}",
              f"v_and_b32 v{ta}, 0xffff0000, v{ta}", f"v_and_b32 v{tb}, 0xffff0000, v{tb}",
              f"v_max_num_f32_e64 v{m}, |v{ta}|, |v{tb}|"]
        for j in (1, 2, 4, 8):  # max over the 16 lanes of this half (one row, 32 columns with the tile pair)
            pr.append(nop + [f"v_max_num_f32_dpp v{m}, v{m}, v{m} row_xmask:{j} row_mask:0xf bank_mask:0xf"])
        pr += [f"v_max_num_f32 v{m}, {F1E4:#x}, v{m}", f"v_mul_f32 v{m}, {F1_448:#x}, v{m}",
               f"v_add_nc_u32 v{ex}, 0x7fffff, v{m}",  # biased exponent of the scale, rounded up
               f"v_lshrrev_b32 v{ex}, 23, v{ex}", f"v_sub_nc_u32 v{i}, 254, v{ex}",
               f"v_lshlrev_b32 v{i}, 23, v{i}",  # 2^-(e - 127)
               f"v_mul_f32 v{ta}, v{ta}, v{i}", f"v_mul_f32 v{tb}, v{tb}, v{i}",
               f"v_max_num_f32 v{ta}, 0xc3e00000, v{ta}", f"v_max_num_f32 v{tb}, 0xc3e00000, v{tb}",
               f"v_min_num_f32 v{ta}, 0x43e00000, v{ta}", f"v_min_num_f32 v{tb}, 0x43e00000, v{tb}",
               f"v_mov_b32 v{qa}, 0", f"v_mov_b32 v{qb}, 0",
               dppu(p, ta, "quad_perm:[1,0,3,2]"), dppu(pa, tb, "quad_perm:[1,0,3,2]"),
               f"v_cvt_pk_fp8_f32 v{qa}, v{ta}, v{p}", f"v_cvt_pk_fp8_f32 v{qb}, v{tb}, v{pa}",
               dppu(p, qa, "quad_perm:[2,3,0,1]"), dppu(pa, qb, "quad_perm:[2,3,0,1]"),
               f"v_lshl_or_b32 v{qa}, v{p}, 16, v{qa}", f"v_lshl_or_b32 v{qb}, v{pa}, 16, v{qb}"]
        if k == 0:
            pr += [f"v_mov_b32 v{qsv[v]}, v{ex}", f"v_mov_b32 v{qso[v]}, v{voff2}"]
        else:
            pr.append(f"v_lshl_or_b32 v{qsv[v]}, v{ex}, {8 * k}, v{qsv[v]}")
        return pr

    for k in range(NK):
        for r0 in range(0, len(rows), B):
            rb = list(rows[r0:r0 + B])
            e("s_wait_xcnt 0x0")
            interleave([mx_prog(b, v, k) for b, v in enumerate(rb)])

            def row_mx(b, v, k=k):
                e("s_and_b32 exec_lo, s102, 0x11111111")
                e(f"global_store_b32 v{slot(b, 0)}, v{slot(b, 7)}, s[56:57] offset:{32 * k}")
                e(f"global_store_b32 v{slot(b, 0)}, v{slot(b, 8)}, s[56:57] offset:{32 * k + 16}")
            stores(rb, row_mx)

    def row_qs(b, v):
        e("s_and_b32 exec_lo, s102, 0x00010001")
        e(f"global_store_{ {1: 'b8', 2: 'b16', 4: 'b32'}[NK]} v{qso[v]}, v{qsv[v]}, s[58:59]")
    stores(rows, row_qs)


PB = max(1, (VEE - VET) // (8 * GT))  # partner partials loaded per wait


if P["OWN"] == 2:  # contiguous blocks of the MW x 8 accumulator rows, all NT tiles
    for w in range(KG):
        mine = {r: [v for v in range(8) if rown(r, v) == w] for r in range(MW)}
        mine = {r: vs for r, vs in mine.items() if vs}
        if not mine:
            continue
        e(f"s_cmp_eq_u32 s3, {w}")
        e(f"s_cbranch_scc0 .Lep_{w}")
        first = True
        for r, vs in mine.items():
            a0 = VACC + 8 * r * NT
            e("s_wait_xcnt 0x0")
            partners = [w2 for w2 in range(KG) if w2 != w]
            lay, cur = {}, 0  # temp VGPR (relative) of (tile, row) a partner; multi-dword loads aligned
            for tt in range(NT):
                for v0, n in runs(vs):
                    cur = -(-cur // n) * n
                    for i in range(n):
                        lay[tt, v0 + i] = cur + i
                    cur += n
            per = -(-cur // 4) * 4  # temp VGPRs a partner (VET is 8-aligned)
            pb = max(1, (VEE - VET) // per)
            for b0 in range(0, len(partners), pb):
                batch = partners[b0:b0 + pb]
                nld = 0
                for bi, w2 in enumerate(batch):
                    for tt in range(NT):
                        for v0, n in runs(vs):
                            dv = VET + bi * per + lay[tt, v0]
                            sfx = {4: "b128", 2: "b64", 1: "b32"}[n]
                            reg = f"v[{dv}:{dv + n - 1}]" if n > 1 else f"v{dv}"
                            e(f"ds_load_{sfx} {reg}, v10 offset:{((r * KG + w2) * NT + tt) * 1024 + 4 * v0}")
                            nld += 1
                per_p = nld // len(batch)
                for bi in range(len(batch)):
                    e(f"s_wait_dscnt {(len(batch) - 1 - bi) * per_p:#x}")
                    for tt in range(NT):
                        for v in vs:
                            d = a0 + 8 * tt + v
                            e(f"v_add_f32 v{d}, v{d}, v{VET + bi * per + lay[tt, v]}")
            e("s_wait_alu depctr_va_vdst(0)")
            if first:
                stamp(21)
                first = False
            e(f"s_add_co_u32 s5, s43, {16 * r}")
            e(f"s_cmp_ge_u32 s5, s18")
            e(f"s_cbranch_scc1 .Lskip_{w}_{r}")
            epilogue(a0, f"{w}_{r}", 0, NT, tuple(vs), r)
            lab(f".Lskip_{w}_{r}")
        lab(f".Lep_{w}")
for w in (range(KG) if P["OWN"] != 2 else ()):
    own = [u for u in range(len(UNITS)) if owner(u) == w]
    if not own:
        continue
    e(f"s_cmp_eq_u32 s3, {w}")
    e(f"s_cbranch_scc0 .Lep_{w}")
    for u in own:
        r, j = UNITS[u]
        a0 = VACC + 8 * (r * NT + j * GT)
        e("s_wait_xcnt 0x0")  # the previous unit's epilogue stores read these temporaries
        partners = [w2 for w2 in range(KG) if w2 != w]
        for b0 in range(0, len(partners), PB):
            batch = partners[b0:b0 + PB]
            for bi, w2 in enumerate(batch):
                for tt in range(GT):
                    for hh in range(2):
                        v = VET + 8 * (bi * GT + tt) + 4 * hh
                        e(f"ds_load_b128 v[{v}:{v + 3}], v10 offset:{redoff(u, w2, tt) + 16 * hh}")
            for bi in range(len(batch)):
                e(f"s_wait_dscnt {(len(batch) - 1 - bi) * 2 * GT:#x}")
                for tt in range(GT):
                    for v in range(8):
                        e(f"v_add_f32 v{a0 + 8 * tt + v}, v{a0 + 8 * tt + v}, v{VET + 8 * (bi * GT + tt) + v}")
        e("s_wait_alu depctr_va_vdst(0)")
        if u == own[0]:
            stamp(21)  # partials of the first owned unit added
        e(f"s_add_co_u32 s5, s43, {16 * r}")
        e(f"s_cmp_ge_u32 s5, s18")  # row tile past M: nothing to store
        e(f"s_cbranch_scc1 .Lskip_{w}_{u}")
        epilogue(a0, f"{w}_{u}", j * GT, GT)
        lab(f".Lskip_{w}_{u}")
    lab(f".Lep_{w}")

if PST:  # every row of the tile is in LDS: whole lines to the 4 destinations
    assert P["OWN"] == 2
    e("s_wait_dscnt 0x0")
    barrier()
    e("s_wait_kmcnt 0x0")  # epi fields (waves without owned rows have not waited)
    e(f"s_mul_i32 s100, s42, {N}")
    e(f"s_mul_i32 s97, s41, {NT * 16}")
    e("s_add_co_u32 s100, s100, s97")  # gc: first output column of the workgroup_item
    if RG > 1:
        e(f"s_mul_i32 s97, s2, {16 * MW}")
        e("s_sub_co_u32 s101, s43, s97")  # m-base of the workgroup_item
    else:
        e("s_mov_b32 s101, s43")
    NL = 32 * KG * RG
    vd, vo, vr = VET, VET + 4, VET + 5
    for pp in range(-(-NPC // NL)):
        e("s_wait_xcnt 0x0")  # the stores of the last round read vd / vo
        e(f"v_add_nc_u32 v{vr}, {pp * NL}, v0")  # piece
        e(f"v_lshlrev_b32 v{vo}, 4, v{vr}")
        e(f"ds_load_b128 v[{vd}:{vd + 3}], v{vo} offset:{STG}" if STG < 65536 else f"v_add_nc_u32 v{vo}, {STG:#x}, v{vo}")
        if STG >= 65536:
            e(f"ds_load_b128 v[{vd}:{vd + 3}], v{vo}")
        e(f"v_and_b32 v{vo}, {2 * NT - 1}, v{vr}")  # 16 B chunk of the row
        e(f"v_lshrrev_b32 v{vr}, {(2 * NT).bit_length() - 1}, v{vr}")  # row in the tile
        e(f"v_cmp_gt_u32 vcc_lo, {RG * 16 * MW}, v{vr}")  # (last round: pieces past the tile)
        e(f"v_add_nc_u32 v{vr}, s101, v{vr}")
        e(f"v_cmp_gt_u32 s102, s18, v{vr}")  # row < M
        e("s_wait_alu depctr_va_sdst(0)")  # SALU reads the VALU-written masks
        e("s_and_b32 s102, s102, vcc_lo")
        e(f"v_mad_u32_u24 v{vr}, v{vr}, s79, s100")
        e(f"v_lshlrev_b32 v{vr}, 1, v{vr}")
        e(f"v_lshl_add_u32 v{vo}, v{vo}, 4, v{vr}")  # byte offset in a destination
        e("s_wait_dscnt 0x0")
        e("s_mov_b32 exec_lo, s102")
        for i in range(4):  # own SGPR base each: no store waits for the translation of the one before
            e(f"global_store_b128 v{vo}, v[{vd}:{vd + 3}], s[{68 + 2 * i}:{69 + 2 * i}] scope:SCOPE_SYS")
        e("s_mov_b32 exec_lo, -1")

# next workgroup_item
stamp(EV_EPI)
e("s_xor_b32 s105, s105, 1")
if OV:  # s40: the prefetched workgroup_item, or >= NI
    e(f"s_cmp_lt_u32 s40, {NI}")
    e("s_cbranch_scc0 .Lend")
    for c_, r_ in zip(CUR, ("s41", "s42", "s43")):
        e(f"s_mov_b32 {r_}, {c_}")
    e("s_branch .Lbody")
lab(".Lnext")
e(f"s_add_co_u32 s40, s40, {GRID}")
e(f"s_cmp_lt_u32 s40, {NI}")
e("s_cbranch_scc1 .Litem")
lab(".Lend")
e("s_wait_loadcnt 0x0")
e("s_wait_kmcnt 0x0")
e("s_wait_storecnt 0x0")
if MC:
    cbar()  # no member exits while a peer's multicast still targets its LDS
stamp(EV_END)
if ST:
    e("global_store_b32 v[12:13], v5, off")
    e("s_wait_storecnt 0x0")
e("s_endpgm")
lab(".Lfunc_end")
e(f".size\t{SYM}, .Lfunc_end-{SYM}")

KA = 216
args = [(o, 8, "global_buffer") for o in range(0, 40, 8)]
args += [(o, 4, "by_value") for o in range(40, 64, 4)]
args += [(o, 8, "by_value") for o in range(64, 104, 8)]
args += [(104, 4, "by_value"), (108, 4, "by_value"), (112, 104, "by_value")]
md = "".join(
    f"      - {{ .offset: {o}, .size: {s}, .value_kind: {k}"
    + (", .address_space: global }\n" if k == "global_buffer" else " }\n")
    for o, s, k in args
)
out.append(
    f"""
	.rodata
	.p2align 6
	.amdhsa_kernel {SYM}
		.amdhsa_group_segment_fixed_size {LDS}
		.amdhsa_kernarg_size {KA}
		.amdhsa_user_sgpr_count {2 + PRE}
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_kernarg_preload_length {PRE}
		.amdhsa_wavefront_size32 1
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr {NV}
		.amdhsa_next_free_sgpr 106
		.amdhsa_reserve_vcc 1
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
	.end_amdhsa_kernel
	.amdgpu_metadata
---
amdhsa.version: [ 1, 2 ]
amdhsa.kernels:
  - .name: {SYM}
    .symbol: {SYM}.kd
    .kernarg_segment_size: {KA}
    .kernarg_segment_align: 8
    .group_segment_fixed_size: {LDS}
    .private_segment_fixed_size: 0
    .wavefront_size: 32
    .sgpr_count: 108
    .vgpr_count: {NV}
    .max_flat_workgroup_size: {32 * KG * RG}
    .args:
"""
    + md
    + "...\n\t.end_amdgpu_metadata\n"
)
with open(P["OUT"], "w") as f:
    f.write("\n".join(out) + "\n")
print(f"{P['OUT']}: grid={GRID} block={32 * KG * RG} LDS={LDS} VGPRs={NV} workgroup_items={NI} k-steps/wave={KSW} "
      f"wmma/wave/workgroup_item={KSW * MW * NT}")
