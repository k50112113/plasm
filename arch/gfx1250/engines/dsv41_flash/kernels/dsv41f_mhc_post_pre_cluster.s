// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// TP4, ten 256-thread WGs per cluster. BF16 fn[24][20480].
// Full tiles require M divisible by TG. Only TG16 supports partial tiles.
.ifndef TG
.set TG, 16
.endif
.if TG == 16
.set RING, 66048
.set ROWS_PER_WAVE, 4
.else
.if TG != 1 && TG != 4
.error "TG must be 1, 4 or 16"
.endif
.ifdef MHC_TAIL
.error "MHC_TAIL requires TG=16"
.endif
// Waves i and i+4 own token i. All eight waves project across K.
.set RING, 4352*TG
.set ROWS_PER_WAVE, 1
.endif
.set SUMS, RING+55296

// s2 wave, s3 split, s4 cluster token, s5 wave token, s6 column bytes.
// v0 tid, v1 lane, v2 xb offset, v3 residual offset, v4 S LDS, v5 sums LDS.
// v16:79 two input rows, v80:95 xb live across both cluster barriers.
// v96:111 S, v112:143 scratch, v144:191 coefficients.
.text
.p2align 8
.if TG == 16
.globl dsv41f_mhc_post_pre_cluster
.type dsv41f_mhc_post_pre_cluster,@function
dsv41f_mhc_post_pre_cluster:
.else
.globl dsv41f_mhc_post_pre_small
.type dsv41f_mhc_post_pre_small,@function
dsv41f_mhc_post_pre_small:
.endif
    s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1
    s_load_b64 s[24:25], s[0:1], 0x60 nv
    s_load_b256 s[8:15], s[0:1], 0 nv
    s_load_b256 s[16:23], s[0:1], 0x40 nv
    s_load_b64 s[26:27], s[0:1], 0xa8 nv
    s_load_b64 s[28:29], s[0:1], 0x98 nv
    s_load_b64 s[30:31], s[0:1], 0xa0 nv
    s_load_b64 s[48:49], s[0:1], 0x80 nv
    s_load_b64 s[50:51], s[0:1], 0xd0 nv
.ifdef MHC_TAIL
    s_load_b32 s76, s[0:1], 0xbc nv  // M
.endif
    v_readfirstlane_b32 s2, v0
    s_lshr_b32 s2, s2, 5
    s_and_b32 s3, ttmp6, 15
.if TG == 16
    s_lshl_b32 s4, ttmp9, 4
.else
    s_mul_i32 s4, ttmp9, TG
.endif
    s_and_b32 s7, s2, 3
.if TG == 16
    s_lshl_b32 s5, s7, 2
    s_add_co_u32 s5, s4, s5
.else
    s_add_co_u32 s5, s4, s7
.endif
    s_lshr_b32 s52, s2, 2
    s_lshl_b32 s6, s3, 1
    s_add_co_u32 s6, s6, s52
    s_lshl_b32 s6, s6, 9
    // Padded S, eight 6912-byte tensor rings, then 1 KiB sums.
    s_mul_i32 s54, s7, 10240
    s_add_co_u32 s54, s54, s6
    s_mov_b32 s55, 0
    s_mov_b32 s32, 1
    s_mul_i32 s33, s2, 6912
    s_add_co_u32 s33, s33, RING
    s_mov_b32 s36, 1
    s_add_co_u32 s37, s33, 3456
    s_mov_b32 s40, 0x7100000
    s_mov_b32 s41, 0x800000
    s_mov_b32 s42, 0x180000
    s_mov_b32 s43, s41
    s_mov_b32 s44, 24
    s_mov_b32 s45, 40960
    s_mov_b32 s46, 0x10000
    s_mov_b32 s47, 0
    s_wait_kmcnt 0
    s_add_nc_u64 s[34:35], s[24:25], s[54:55]
    s_bitset1_b32 s35, 31
    s_add_nc_u64 s[38:39], s[34:35], 128
    tensor_load_to_lds s[32:35], s[40:47] th:TH_LOAD_NT
    v_nop
    s_wait_tensorcnt 10
    tensor_load_to_lds s[36:39], s[40:47] th:TH_LOAD_NT
    v_nop
.ifdef MHC_TAIL
    // Signed remaining rows can be negative for entirely inactive waves.
    s_sub_u32 s77, s76, s5
    s_sub_u32 s78, s76, s4
    s_min_u32 s78, s78, 16
.endif
    v_and_b32 v1, 31, v0
    v_lshlrev_b32 v6, 4, v1
    v_add_nc_u32 v7, s6, v6
    s_mul_i32 s53, s5, 10240
    v_add_nc_u32 v2, s53, v7
    s_lshl_b32 s53, s53, 2
    v_add_nc_u32 v3, s53, v7
    s_mul_i32 s53, s7, 4128*ROWS_PER_WAVE
    s_lshl_b32 s54, s52, 11
    s_add_co_u32 s53, s53, s54
    v_add_nc_u32 v4, s53, v6
.if TG == 16
    s_lshl_b32 s53, s7, 5
.else
    s_lshl_b32 s53, s7, 3
.endif
    s_lshl_b32 s54, s52, 9
    s_add_co_u32 s53, s53, s54
    s_add_co_u32 s53, s53, SUMS
    v_and_b32 v5, 24, v1
    v_lshl_add_u32 v5, v5, 4, s53
    v_and_b32 v8, 7, v1
    s_mul_i32 s53, s5, 96
    v_mov_b32 v9, s53
    .irp i,12,13,14,15
        v_mov_b32 v[\i], 0x80008000
    .endr

.macro fetch base, row, c
.ifdef MHC_TAIL
    s_cmp_le_i32 s77, \row
    s_cbranch_scc1 .Lfetched\@
.endif
    .irp j,0,1,2,3
        global_load_b128 v[\base+4*\j:\base+4*\j+3], v2, s[8+2*\j:9+2*\j] offset:10240*\row scope:SCOPE_SYS
    .endr
    .irp j,0,1,2,3
        global_load_b128 v[\base+16+4*\j:\base+19+4*\j], v3, s[16:17] offset:40960*\row+10240*\j
    .endr
    .irp j,0,4,8,12,16,20
        global_load_b128 v[\c+0+\j:\c+3+\j], v9, s[20:21] offset:96*\row+4*\j
    .endr
.ifdef MHC_TAIL
.Lfetched\@:
.endif
.endm

// Reduce one 64-column octet in lane order. v136:137 hold even and odd
// S pair sums and v138:139 hold the matching xb sums. DPP8 broadcasts
// the selected lane within each octet directly into the FP32 add.
.macro sum_init
    .irp j,0,1,2,3
        v_mov_b32 v[136+\j], 0
    .endr
.endm
.macro sum_step lane, pair
    .irp j,0,1,2,3
        v_add_f32_dpp v[136+\j], v[128+\pair+(\j/2)*4+(\j%2)], v[136+\j] dpp8:[\lane,\lane,\lane,\lane,\lane,\lane,\lane,\lane]
    .endr
.endm
.macro sum_store row
    v_add_f32 v136, v136, v137
    v_add_f32 v137, v138, v139
    v_cmpx_eq_u32_e32 \row, v8
    ds_store_b64 v5, v[136:137] offset:8*\row
    s_mov_b32 exec_lo, -1
.endm

.macro consume base, row, c
.ifdef MHC_TAIL
    s_cmp_le_i32 s77, \row
    s_cbranch_scc1 .Lpad\@
.endif
    s_mov_b32 s54, 0x100000
.Lcheck\@:
    s_wait_loadcnt 0
    // Five independent minima cover 15 packed words. Merge the last word
    // into the second branch, then test both signed halves of the result.
    .irp j,0,1,2,3,4
        v_pk_min3_i16 v[112+\j], v[\base+3*\j], v[\base+3*\j+1], v[\base+3*\j+2]
    .endr
    v_pk_min3_i16 v112, v112, v113, v114
    v_pk_min3_i16 v115, v115, v116, v[\base+15]
    v_pk_min_i16 v112, v112, v115
    v_min3_i16 v112.l, v112.l, v112.h, v112.l
    v_cmp_eq_i16_e32 vcc_lo, 0x8000, v112.l
    s_cbranch_vccz .Lready\@
    s_sub_u32 s54, s54, 1
    s_cmp_eq_u32 s54, 0
    s_cbranch_scc1 .Ltimeout\@
    .irp j,0,1,2,3
        global_load_b128 v[\base+4*\j:\base+4*\j+3], v2, s[8+2*\j:9+2*\j] offset:10240*\row scope:SCOPE_SYS
    .endr
    s_branch .Lcheck\@
.Ltimeout\@:
    s_cmp_eq_u64 s[50:51], 0
    s_cbranch_scc1 .Lready\@
    v_mov_b32 v112, 0
    v_mov_b32 v113, 1
    global_store_b32 v112, v113, s[50:51] scope:SCOPE_SYS
    s_wait_xcnt 0
.Lready\@:
    .irp j,0,1,2,3
        global_store_b128 v2, v[12:15], s[8+2*\j:9+2*\j] offset:10240*\row scope:SCOPE_SYS
    .endr
    // Interleave four independent pairs, then recycle the inbox registers.
    .irp j,0,4,8,12
        .irp p,0,1,2,3
            .if \j == 0
                v_fma_mix_f32_bf16 v[112+2*\p], v[\base+\p], 1.0, 0 op_sel_hi:[1,0,0]
                v_fma_mix_f32_bf16 v[113+2*\p], v[\base+\p], 1.0, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]
            .else
                v_fma_mix_f32_bf16 v[112+2*\p], v[\base+\p+\j], 1.0, v[112+2*\p] op_sel_hi:[1,0,0]
                v_fma_mix_f32_bf16 v[113+2*\p], v[\base+\p+\j], 1.0, v[113+2*\p] op_sel:[1,0,0] op_sel_hi:[1,0,0]
            .endif
        .endr
    .endr
    .irp p,0,1,2,3
        v_cvt_pk_bf16_f32 v[\base+\p], v[112+2*\p], v[113+2*\p]
    .endr
    .irp p,0,1,2,3
        v_lshlrev_b32 v10, 16, v[\base+\p]
        v_and_b32 v11, 0xffff0000, v[\base+\p]
        // Reuse unpacked R for all four outputs. Keep separate MUL and
        // ADD to round each product before accumulation.
        .irp j,0,1,2,3
            v_lshlrev_b32 v[112+2*\j], 16, v[\base+16+\p+4*\j]
            v_and_b32 v[113+2*\j], 0xffff0000, v[\base+16+\p+4*\j]
        .endr
        .irp k,0,1,2,3
            v_pk_mul_f32 v[136+2*\k:137+2*\k], v[112:113], v[\c+8+(\k/2)*2:\c+9+(\k/2)*2] op_sel:[0,(\k%2)] op_sel_hi:[1,(\k%2)]
        .endr
        .irp j,1,2,3,4
            .irp k,0,1,2,3
                .if \j == 4
                    v_pk_mul_f32 v[120+2*\k:121+2*\k], v[10:11], v[\c+4+(\k/2)*2:\c+5+(\k/2)*2] op_sel:[0,(\k%2)] op_sel_hi:[1,(\k%2)]
                .else
                    v_pk_mul_f32 v[120+2*\k:121+2*\k], v[112+2*\j:113+2*\j], v[\c+8+4*\j+(\k/2)*2:\c+9+4*\j+(\k/2)*2] op_sel:[0,(\k%2)] op_sel_hi:[1,(\k%2)]
                .endif
            .endr
            .irp k,0,1,2,3
                v_pk_add_f32 v[136+2*\k:137+2*\k], v[136+2*\k:137+2*\k], v[120+2*\k:121+2*\k]
            .endr
        .endr
        .irp k,0,1,2,3
            v_cvt_pk_bf16_f32 v[96+4*\k+\p], v[136+2*\k], v[137+2*\k]
        .endr
    .endr
    // All rounded S pairs are ready. Advance four column pairs in parallel,
    // preserving stream order for xb and low/high order for the square sums.
    .irp p,0,1,2,3
        v_mov_b32 v[128+\p], 0
    .endr
    .irp k,0,1,2,3
        .irp p,0,1,2,3
            v_lshlrev_b32 v[112+2*\p], 16, v[96+4*\k+\p]
            v_and_b32 v[113+2*\p], 0xffff0000, v[96+4*\k+\p]
        .endr
        .irp p,0,1,2,3
            v_pk_mul_f32 v[120+2*\p:121+2*\p], v[112+2*\p:113+2*\p], v[112+2*\p:113+2*\p]
            .if \k == 0
                v_pk_mul_f32 v[136+2*\p:137+2*\p], v[112+2*\p:113+2*\p], v[\c+(\k/2)*2:\c+1+(\k/2)*2] op_sel:[0,(\k%2)] op_sel_hi:[1,(\k%2)]
            .else
                v_pk_mul_f32 v[112+2*\p:113+2*\p], v[112+2*\p:113+2*\p], v[\c+(\k/2)*2:\c+1+(\k/2)*2] op_sel:[0,(\k%2)] op_sel_hi:[1,(\k%2)]
            .endif
        .endr
        .irp p,0,1,2,3
            v_add_f32 v[128+\p], v[128+\p], v[120+2*\p]
        .endr
        .irp p,0,1,2,3
            .if \k != 0
                v_pk_add_f32 v[136+2*\p:137+2*\p], v[136+2*\p:137+2*\p], v[112+2*\p:113+2*\p]
            .endif
            v_add_f32 v[128+\p], v[128+\p], v[121+2*\p]
        .endr
    .endr
    .irp p,0,1,2,3
        v_cvt_pk_bf16_f32 v[80+4*\row+\p], v[136+2*\p], v[137+2*\p]
    .endr
    .irp p,0,1,2,3
        v_lshlrev_b32 v[112+2*\p], 16, v[80+4*\row+\p]
        v_and_b32 v[113+2*\p], 0xffff0000, v[80+4*\row+\p]
    .endr
    .irp p,0,1,2,3
        v_pk_mul_f32 v[112+2*\p:113+2*\p], v[112+2*\p:113+2*\p], v[112+2*\p:113+2*\p]
    .endr
    .irp p,0,1,2,3
        v_add_f32 v[132+\p], v[112+2*\p], v[113+2*\p]
    .endr
    .irp k,0,1,2,3
        global_store_b128 v3, v[96+4*\k:99+4*\k], s[18:19] offset:40960*\row+10240*\k
        ds_store_b128 v4, v[96+4*\k:99+4*\k] offset:4128*\row+512*\k
    .endr
    global_store_b128 v2, v[80+4*\row:83+4*\row], s[48:49] offset:10240*\row
    .if \row != ROWS_PER_WAVE-1
        sum_init
        .irp lane,0,1,2,3,4,5,6,7
            sum_step \lane, 0
            sum_step \lane, 2
        .endr
        sum_store \row
    .endif
    s_wait_xcnt 0
.ifdef MHC_TAIL
    s_branch .Lconsumed\@
.Lpad\@:
    // WMMA still needs a full 16-row LDS tile. Never access a padded
    // inbox, including its reset store. All waves reach both barriers.
    .irp j,0,1,2,3
        v_mov_b32 v[112+\j], 0
    .endr
    .irp k,0,1,2,3
        ds_store_b128 v4, v[112:115] offset:4128*\row+512*\k
    .endr
    .if \row == 3
        // The final row's sum is deferred to the WMMA pipeline.
        .irp j,0,1,2,3,4,5,6,7
            v_mov_b32 v[128+\j], 0
        .endr
    .else
        v_cmpx_eq_u32_e32 \row, v8
        ds_store_b64 v5, v[112:113] offset:8*\row
        s_mov_b32 exec_lo, -1
    .endif
.Lconsumed\@:
.endif
.endm

.if TG == 16
.irp pair,0,2
    fetch 16, \pair, 144
    fetch 48, (\pair+1), 168
    consume 16, \pair, 144
    consume 48, (\pair+1), 168
.endr
.else
    s_cmp_ge_u32 s7, TG
    s_cbranch_scc1 .Lproject
    fetch 16, 0, 144
    consume 16, 0, 144
.Lproject:
.endif

.macro sync_wg
    s_wait_dscnt 0
    s_barrier_signal -1
    s_barrier_wait 0xffff
.endm
.macro sync_cluster
    s_wait_storecnt 0
    s_wait_loadcnt 0
    s_cmp_eq_u32 0, 0
    s_barrier_signal_isfirst -1
    s_barrier_wait 0xffff
    s_cbranch_scc0 .Ljoin\@
    s_barrier_signal -3
.Ljoin\@:
    s_barrier_wait 0xfffd
.endm
    // One wave per 256-column unit. Lane r reads token r and weight rows
    // r and 16+(r%8). The high half-wave reads the next 16 K elements.
    v_and_b32 v10, 15, v1
    v_and_b32 v11, 16, v1
    v_lshlrev_b32 v11, 1, v11
.if TG == 16
    v_mul_lo_u32 v12, v10, 4128
.else
    // Repeat live S rows for unused WMMA rows.
    v_and_b32 v12, TG-1, v10
    v_mul_lo_u32 v12, v12, 4128
.endif
    s_lshl_b32 s53, s2, 9
    v_add_nc_u32 v12, s53, v12
    v_add_nc_u32 v12, v12, v11
    v_mul_lo_u32 v13, v10, 144
    v_and_b32 v14, 7, v1
    v_mul_lo_u32 v14, v14, 144
    v_add_nc_u32 v11, s33, v11
    v_add_nc_u32 v13, v13, v11
    v_add_nc_u32 v14, v14, v11
    sync_wg

    // Overlap the last live row's sums with LDS waits and WMMAs.
    sum_init
    .irp blk,0,1,2,3
        .if \blk == 3
            s_wait_tensorcnt 0
        .else
            s_wait_tensorcnt 1
        .endif
        .irp k,0,1
            .irp h,0,4
                ds_load_b128 v[16+24*\k+\h:19+24*\k+\h], v12 offset:128*\blk+64*\k+4*\h
                ds_load_b128 v[24+24*\k+\h:27+24*\k+\h], v13 offset:3456*(\blk%2)+64*\k+4*\h
                ds_load_b128 v[32+24*\k+\h:35+24*\k+\h], v14 offset:3456*(\blk%2)+2304+64*\k+4*\h
            .endr
        .endr
        sum_step (2*\blk), 0
        s_wait_dscnt 6
        .if \blk == 0
            v_wmma_f32_16x16x32_bf16 v[64:71], v[16:23], v[24:31], 0
            sum_step (2*\blk), 2
            v_wmma_f32_16x16x32_bf16 v[72:79], v[16:23], v[32:39], 0
        .else
            v_wmma_f32_16x16x32_bf16 v[64:71], v[16:23], v[24:31], v[64:71]
            sum_step (2*\blk), 2
            v_wmma_f32_16x16x32_bf16 v[72:79], v[16:23], v[32:39], v[72:79]
        .endif
        sum_step (2*\blk+1), 0
        s_wait_dscnt 0
        .if \blk < 2
            s_add_nc_u64 s[34+4*\blk:35+4*\blk], s[34+4*\blk:35+4*\blk], 256
            tensor_load_to_lds s[32+4*\blk:35+4*\blk], s[40:47] th:TH_LOAD_NT
            v_nop
        .endif
        v_wmma_f32_16x16x32_bf16 v[64:71], v[40:47], v[48:55], v[64:71]
        sum_step (2*\blk+1), 2
        v_wmma_f32_16x16x32_bf16 v[72:79], v[40:47], v[56:63], v[72:79]
    .endr
.if TG == 16
    sum_store 3
    // Alias the finished ring with 16 x 24 FP32 accumulators.
.else
    s_cmp_ge_u32 s7, TG
    s_cbranch_scc1 .Lpartial
    sum_store 0
.Lpartial:
.endif
    v_and_b32 v11, 16, v1
    v_mul_lo_u32 v11, v11, 48
    v_lshl_add_u32 v11, v10, 2, v11
    v_add_nc_u32 v11, s33, v11
    .irp i,0,1,2,3,4,5,6,7
    .if TG == 16 || \i < 4
        ds_store_b32 v11, v[64+\i] offset:96*\i
    .endif
    .endr
    v_cmpx_gt_u32_e32 8, v10
    .irp i,0,1,2,3,4,5,6,7
    .if TG == 16 || \i < 4
        ds_store_b32 v11, v[72+\i] offset:64+96*\i
    .endif
    .endr
    s_mov_b32 exec_lo, -1
    sync_wg
.if TG == 16
    // First four waves write 128 bytes per token and split into xn.
    s_cmp_ge_u32 s2, 4
.else
    s_cmp_ge_u32 s2, 1
.endif
    s_cbranch_scc1 .Lrecords_done
    v_lshrrev_b32 v12, 3, v0
.if TG != 16
    v_and_b32 v12, TG-1, v12
.endif
    v_and_b32 v13, 7, v0
.ifdef MHC_TAIL
    v_cmp_gt_u32_e64 s79, s78, v12
.endif
    v_add_nc_u32 v14, s4, v12
    v_mul_lo_u32 v14, v14, 10240
    s_lshl_b32 s53, s3, 7
    v_add_nc_u32 v14, s53, v14
    v_lshl_add_u32 v14, v13, 4, v14
    v_mul_lo_u32 v15, v12, 96
    v_lshl_add_u32 v15, v13, 4, v15
    v_add_nc_u32 v15, RING-16, v15
    v_lshlrev_b32 v12, 3, v12
    v_add_nc_u32 v12, SUMS, v12
    .irp i,0,1,2,3,4,5,6,7
        ds_load_b64 v[48+2*\i:49+2*\i], v12 offset:128*\i
        ds_load_b128 v[16+4*\i:19+4*\i], v15 offset:6912*(\i/2)+27648*(\i%2)
    .endr
    s_wait_dscnt 0
    .irp i,1,2,3,4,5,6,7
        v_pk_add_f32 v[48:49], v[48:49], v[48+2*\i:49+2*\i]
        v_pk_add_f32 v[16:17], v[16:17], v[16+4*\i:17+4*\i]
        v_pk_add_f32 v[18:19], v[18:19], v[18+4*\i:19+4*\i]
    .endr
    v_cmp_eq_u32 vcc_lo, 0, v13
    v_cndmask_b32 v16, v16, v48, vcc_lo
    v_cndmask_b32 v17, v17, v49, vcc_lo
    v_cmpx_gt_u32_e32 7, v13
.if TG != 16
    v_cmpx_gt_u32_e32 TG*8, v1
.endif
.ifdef MHC_TAIL
    s_and_b32 exec_lo, exec_lo, s79
.endif
    global_store_b128 v14, v[16:19], s[26:27] scope:SCOPE_DEV
    s_mov_b32 exec_lo, -1
.Lrecords_done:
    sync_cluster
    global_inv scope:SCOPE_SE
.if TG == 16
    // Each quad gathers the four xsq values for its wave. Wave zero
    // also owns gates for split and split+10, one token per half-wave.
.else
    s_cmp_ge_u32 s7, TG
    s_cbranch_scc1 .Lgathered
.endif
    s_load_b128 s[56:59], s[0:1], 0x68 nv
    s_load_b64 s[60:61], s[0:1], 0x78 nv
    s_load_b64 s[62:63], s[0:1], 0xc0 nv
    v_and_b32 v8, 3, v1
.if TG == 16
    v_add_nc_u32 v9, s5, v8
.ifdef MHC_TAIL
    // Inactive quad lanes read the last live record. Their outputs are skipped.
    s_sub_u32 s79, s76, 1
    v_min_u32 v9, s79, v9
.endif
.else
    v_mov_b32 v9, s5
.endif
    v_mul_lo_u32 v9, v9, 10240
    .irp i,0,1,2,3,4,5,6,7,8,9
        global_load_b32 v[96+\i], v9, s[26:27] offset:128*\i+4
    .endr
    s_wait_kmcnt 0
    global_load_b128 v[16:19], v7, s[60:61]
    s_cmp_lg_u32 s2, 0
    s_cbranch_scc1 .Lgathered
    s_load_b64 s[64:65], s[0:1], 0x58 nv
    s_load_b64 s[66:67], s[58:59], 0 nv
    s_load_b32 s68, s[58:59], 8 nv
.if TG == 16
    v_lshrrev_b32 v11, 4, v1
    v_mul_lo_u32 v11, v11, 10
    v_add_nc_u32 v11, s3, v11
.ifdef MHC_TAIL
    // Reuse the exact half-wave mask for gate output after the barrier.
    v_cmp_gt_u32_e64 s79, s78, v11
    s_mov_b32 exec_lo, s79
    s_cbranch_execz .Lrestore_gate
.else
    v_cmpx_gt_u32_e32 16, v11
.endif
.else
    s_cmp_ge_u32 s3, TG
    s_cbranch_scc1 .Lgathered
    s_mov_b32 exec_lo, 0xffff
    v_mov_b32 v11, s3
.endif
    v_add_nc_u32 v11, s4, v11
    v_mul_lo_u32 v12, v11, 10240
    v_mul_lo_u32 v140, v11, 96
    v_lshl_add_u32 v140, v10, 2, v140
    v_lshl_add_u32 v13, v10, 2, v12
    v_lshlrev_b32 v14, 2, v10
    global_load_b32 v136, v14, s[56:57] offset:32
    .irp i,0,1,2,3,4,5,6,7,8,9
        global_load_b32 v[106+\i], v12, s[26:27] offset:128*\i
        global_load_b32 v[116+\i], v13, s[26:27] offset:128*\i+48
    .endr
    v_cmpx_gt_u32_e32 8, v10
    global_load_b32 v137, v14, s[56:57]
    .irp i,0,1,2,3,4,5,6,7,8,9
        global_load_b32 v[126+\i], v13, s[26:27] offset:128*\i+16
    .endr
.ifdef MHC_TAIL
.Lrestore_gate:
.endif
    s_mov_b32 exec_lo, -1
.Lgathered:
    sync_cluster

// Correct rounding of sqrt and reciprocal before the BF16 and FP8 casts.
// Wave zero interleaves the ten-way S norm and both gate reductions.
// Only lanes 0..7 of each half-wave consume the pre/post result in v142.
.macro rms start, scale
    v_mov_b32 v28, 0
    .if \start == 106
        v_mov_b32 v141, 0
        v_mov_b32 v142, 0
    .endif
    .irp i,0,1,2,3,4,5,6,7,8,9
        v_add_f32 v28, v28, v[\start+\i]
        .if \start == 106
            v_add_f32 v141, v141, v[116+\i]
            v_add_f32 v142, v142, v[126+\i]
        .endif
    .endr
    v_mul_f32 v28, \scale, v28
    v_add_f32 v28, s62, v28
    v_cmp_gt_f32_e32 vcc_lo, 0xf800000, v28
    v_mul_f32 v64, 0x4f800000, v28
    v_cndmask_b32 v28, v28, v64, vcc_lo
    v_sqrt_f32 v64, v28
    v_cmp_class_f32_e64 s69, v28, 0x260
    v_add_nc_u32 v65, -1, v64
    v_add_nc_u32 v66, 1, v64
    v_fma_f32 v67, -v65, v64, v28
    v_fma_f32 v68, -v66, v64, v28
    v_cmp_ge_f32_e64 s70, 0, v67
    v_cmp_lt_f32_e64 s71, 0, v68
    v_cndmask_b32_e64 v64, v64, v65, s70
    v_cndmask_b32_e64 v64, v64, v66, s71
    v_mul_f32 v65, 0x37800000, v64
    v_cndmask_b32 v64, v64, v65, vcc_lo
    v_cndmask_b32_e64 v28, v64, v28, s69
    v_div_scale_f32 v64, null, v28, v28, 1.0
    v_div_scale_f32 v65, vcc_lo, 1.0, v28, 1.0
    v_rcp_f32 v66, v64
    v_fma_f32 v67, -v64, v66, 1.0
    v_fmac_f32 v66, v67, v66
    v_mul_f32 v67, v65, v66
    v_fma_f32 v68, -v64, v67, v65
    v_fmac_f32 v67, v68, v66
    v_fma_f32 v64, -v64, v67, v65
    v_div_fmas_f32 v64, v64, v66, v67
    v_div_fixup_f32 v28, v64, v28, 1.0
.endm
.if TG != 16
    s_cmp_ge_u32 s7, TG
    s_cbranch_scc1 .Ldone
.endif
    rms 96, 0x394ccccd
    // Reuse the retired xsq inputs v96:103. Process eight elements by
    // stage so the products are ready for the next multiply or conversion.
    v_lshrrev_b32 v20, 1, v2
    v_lshrrev_b32 v21, 6, v2
    v_and_b32 v21, -4, v21
    v_mov_b32 v22, 0
    .irp i,0,1,2,3
    .if \i < ROWS_PER_WAVE
.ifdef MHC_TAIL
        s_cmp_le_i32 s77, \i
        s_cbranch_scc1 .Lscales
.endif
        v_mov_b32_dpp v29, v28 quad_perm:[\i,\i,\i,\i] row_mask:0xf bank_mask:0xf
        v_mov_b32 v30, 0x38d1b717
        .irp p,0,1,2,3
            v_fma_mix_f32_bf16 v[96+2*\p], v[80+4*\i+\p], v29, neg(0) op_sel_hi:[1,0,0]
            v_fma_mix_f32_bf16 v[97+2*\p], v[80+4*\i+\p], v29, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
        .endr
        .irp p,0,1,2,3
            v_fma_mix_f32_bf16 v[96+2*\p], v[16+\p], v[96+2*\p], neg(0) op_sel_hi:[1,0,0]
            v_fma_mix_f32_bf16 v[97+2*\p], v[16+\p], v[97+2*\p], neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]
        .endr
        .irp p,0,1,2,3
            v_cvt_pk_bf16_f32 v[36+\p], v[96+2*\p], v[97+2*\p]
        .endr
        .irp p,0,1,2,3
            v_lshlrev_b32 v[40+2*\p], 16, v[36+\p]
            v_and_b32 v[41+2*\p], 0xffff0000, v[36+\p]
        .endr
        .irp p,0,1,2,3
            v_max3_num_f32 v30, v30, |v[40+2*\p]|, |v[41+2*\p]|
        .endr
        global_store_b128 v2, v[36:39], s[26:27] offset:10240*\i
        .irp l,0,1,2,3
            v_mov_b32_dpp v[48+\l], v30 quad_perm:[\l,\l,\l,\l] row_mask:0xf bank_mask:0xf
        .endr
        v_max3_num_f32 v30, v48, v49, v50
        v_max_num_f32 v30, v30, v51
        v_mul_f32 v30, 0x3b124925, v30
        v_add_nc_u32 v30, 0x7fffff, v30
        v_lshrrev_b32 v30, 23, v30
        v_sub_nc_u32 v31, 254, v30
        v_lshlrev_b32 v31, 23, v31
        v_cmp_eq_u32 vcc_lo, \i, v8
        v_cndmask_b32 v22, v22, v30, vcc_lo
        .irp p,0,1,2,3
            v_mul_f32 v[96+2*\p], v[40+2*\p], v31
            v_mul_f32 v[97+2*\p], v[41+2*\p], v31
        .endr
        .irp p,0,1,2,3
            v_cvt_pk_fp8_f32 v[52+\p].l, v[96+2*\p], v[97+2*\p]
        .endr
        v_perm_b32 v56, v53, v52, 0x05040100
        v_perm_b32 v57, v55, v54, 0x05040100
        global_store_b64 v20, v[56:57], s[28:29] offset:5120*\i
        s_wait_xcnt 0
    .endif
    .endr
.ifdef MHC_TAIL
.Lscales:
.endif
    // Pack four 32-column scale bytes per half-wave, one lane per token.
    v_permlane16_b32 v44, v22, 0x32103210, 0x32103210
    v_permlane16_b32 v45, v22, 0x76547654, 0x76547654
    v_permlane16_b32 v46, v22, 0xba98ba98, 0xba98ba98
    v_permlane16_b32 v47, v22, 0xfedcfedc, 0xfedcfedc
    v_lshl_or_b32 v44, v45, 8, v44
    v_lshl_or_b32 v46, v47, 8, v46
    v_lshl_or_b32 v44, v46, 16, v44
.if TG == 16
    v_mul_lo_u32 v45, v8, 160
    v_add_nc_u32 v21, v21, v45
    v_cmpx_gt_u32_e32 4, v10
.ifdef MHC_TAIL
    v_cmpx_gt_i32_e32 s77, v8
.endif
.else
    v_cmpx_eq_u32_e32 0, v10
.endif
    global_store_b32 v21, v44, s[30:31]
    s_mov_b32 exec_lo, -1
    s_wait_xcnt 0
    s_cmp_lg_u32 s2, 0
    s_cbranch_scc1 .Ldone
    s_wait_kmcnt 0
.if TG == 16
.ifdef MHC_TAIL
    s_mov_b32 exec_lo, s79
    s_cbranch_execz .Ldone
.else
    s_cmp_lt_u32 s3, 6
    s_cselect_b32 exec_lo, -1, 0xffff
.endif
.else
    s_cmp_ge_u32 s3, TG
    s_cbranch_scc1 .Ldone
    s_mov_b32 exec_lo, 0xffff
.endif
    rms 106, 0x384ccccd

// Exponential with split log2(e) and integer range reduction.
.macro natural_exp
    v_mul_f32 v41, 0x3fb8aa3b, v40
    v_fma_f32 v42, v40, 0x3fb8aa3b, -v41
    v_fma_f32 v42, v40, 0x32a5705f, v42
    v_rndne_f32 v43, v41
    v_sub_f32 v41, v41, v43
    v_cvt_i32_f32 v43, v43
    v_add_f32 v41, v41, v42
    v_exp_f32 v41, v41
    v_ldexp_f32 v41, v41, v43
    v_cmp_gt_f32 vcc_lo, 0xc2ce8ed0, v40
    v_cndmask_b32 v41, v41, 0, vcc_lo
    v_cmp_lt_f32 vcc_lo, 0x42b17218, v40
    v_cndmask_b32_e64 v40, v41, 0x7f800000, vcc_lo
.endm
.macro quad
    .irp l,0,1,2,3
        v_mov_b32_dpp v[44+\l], v40 quad_perm:[\l,\l,\l,\l] row_mask:0xf bank_mask:0xf
    .endr
.endm
.macro normalize eps
    v_add_f32 v44, v44, v45
    v_add_f32 v44, v44, v46
    v_add_f32 v44, v44, v47
    .if \eps
        v_add_f32 v44, s63, v44
    .endif
    v_rcp_f32 v44, v44
    v_mul_f32 v40, v44, v40
.endm
    s_mov_b32 s74, exec_lo
    v_cmpx_gt_u32_e32 8, v10
    v_mul_f32 v40, v142, v28
    v_cmp_gt_u32 vcc_lo, 4, v10
    v_mov_b32 v41, s67
    v_cndmask_b32_e64 v41, v41, s66, vcc_lo
    v_mul_f32 v40, v40, v41
    v_add_f32 v40, v40, v137
    v_xor_b32 v40, 0x80000000, v40
    natural_exp
    v_add_f32 v40, 1.0, v40
    v_rcp_f32 v40, v40
    v_add_f32 v41, s63, v40
    v_add_f32 v42, v40, v40
    v_cmp_gt_u32 vcc_lo, 4, v10
    v_cndmask_b32 v40, v42, v41, vcc_lo
    global_store_b32 v140, v40, s[64:65]
    s_wait_xcnt 0
    s_mov_b32 exec_lo, s74
    v_mul_f32 v40, v141, v28
    v_mul_f32 v40, s68, v40
    v_add_f32 v40, v40, v136
    quad
    v_max3_num_f32 v44, v44, v45, v46
    v_max_num_f32 v44, v44, v47
    v_sub_f32 v40, v40, v44
    natural_exp
    quad
    normalize 0
    v_add_f32 v40, s63, v40
    s_mov_b32 s75, 20
    s_branch .Lcolumn
.Lsinkhorn:
    quad
    normalize 1
.Lcolumn:
    v_permlane16_b32 v44, v40, 0x32103210, 0x32103210
    v_permlane16_b32 v45, v40, 0x76547654, 0x76547654
    v_permlane16_b32 v46, v40, 0xba98ba98, 0xba98ba98
    v_permlane16_b32 v47, v40, 0xfedcfedc, 0xfedcfedc
    normalize 1
    s_sub_u32 s75, s75, 1
    s_cmp_lg_u32 s75, 0
    s_cbranch_scc1 .Lsinkhorn
    global_store_b32 v140, v40, s[64:65] offset:32
.Ldone:
    s_wait_storecnt 0
    s_endpgm
.Lend:
.macro descriptor name
.size \name,.-\name
.section .rodata,"a",@progbits
.p2align 6
.amdhsa_kernel \name
    .amdhsa_group_segment_fixed_size SUMS+1024
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 216
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_wavefront_size32 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 192
    .amdhsa_next_free_sgpr 80
    .amdhsa_reserve_vcc 1
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_memory_ordered 1
    .amdhsa_forward_progress 1
    .amdhsa_inst_pref_size instprefsize(.Lend-\name)
.end_amdhsa_kernel
.endm
.if TG == 16
    descriptor dsv41f_mhc_post_pre_cluster
.else
    descriptor dsv41f_mhc_post_pre_small
.endif
