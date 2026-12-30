/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * CPU checks for K_GEMM_DGW0.. (DSV41_GEMM_DGW): default byte-identity, M=17..96 dispatch per weight bit (every
 * GEMM of an enabled weight in range takes its build, none outside), the W_COMP G=2 / G=1 builds, the fused epilogues
 * only with PL_FUSE_EPI, the engine's kernarg layout (compact ws, x [M][G Kp], planar shared-X W_COMP), and negative
 * plan_check / kargs guards. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "dsv41_kargs.h"
#include "dsv41_kargs_abi.h"
#include "dsv41_step_plan.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { if (fails++ < 30) { printf("  FAIL " __VA_ARGS__); printf("\n"); } } } while (0)

static Dsv41Plan P0, P1;
static Dsv41Arena A;
static uint8_t KBUF[2 * 1024 * 1024];
static uint32_t KOFF[PL_MAX_LAUNCH], KGRID[PL_MAX_LAUNCH];

static void setup_bind(Dsv41Bind *b, Dsv41WRef W[PL_LAYERS + 4][W_COUNT], uint8_t *dummy) {
    memset(b, 0, sizeof *b);
    const uint64_t d = (uint64_t)(uintptr_t)dummy;
    for (int L = 0; L < PL_LAYERS + 4; ++L) {
        for (int w = 0; w < W_COUNT; ++w) {
            const uint64_t base = d + (uint64_t)(L * W_COUNT + w) * 256ull;
            W[L][w] = (Dsv41WRef){base, base + 64, base + 128, base + 192};
        }
    }
    b->rank = 1;
    b->w = (const Dsv41WRef (*)[W_COUNT])W;
    b->ws_n32k4 = NULL; /* the dgw builds read the native compact ws */
    for (int L = 0; L < PL_LAYERS; ++L) {
        b->pool[L].swa_kv = d + 1024;
        b->pool[L].swa_sc = d + 2048;
        b->pool[L].comp_kv = d + 3072;
        b->pool[L].comp_sc = d + 4096;
        b->pool[L].prev_v = d + 5120;
        b->pool[L].prev_g = d + 6144;
    }
    for (int i = 0; i < B_COUNT; ++i) b->ext[i] = d + 8192 + (uint64_t)i * 64ull;
    for (int r = 0; r < 4; ++r) b->arena_va[r] = d + 32768 + (uint64_t)r * 4096ull;
    b->rot[0] = d + 4096;
    b->rot[1] = d + 4608;
    b->zero_stream = d + 4096;
    b->first_coef = d + 4096;
}

static const int WTS[4] = {W_WQKV_A, W_COMP, W_WO_A, W_WO_B};

/* GEMM launches of weight wt (any build) */
static uint32_t n_gemm(const Dsv41Plan *p, int wt) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < p->n; ++i) n += p->l[i].wt == wt && p->l[i].g_n != 0;
    return n;
}
static uint32_t n_dgw(const Dsv41Plan *p, int wt) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < p->n; ++i) n += p->l[i].wt == wt && dsv41_kernel_is_dgw(p->l[i].kernel);
    return n;
}

int main(void) {
    const char *why = "";
    const uint32_t ms[] = {1, 6, 16, 17, 24, 32, 33, 42, 64, 65, 77, 96};
    const size_t nms = sizeof ms / sizeof *ms;
    const uint32_t fl_epi = PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE | PL_FUSE_SHARED;
    const uint32_t fl_noepi = PL_FUSE_ZERO | PL_FUSE_MOE;

    /* 1. default off, invalid masks refused */
    CHECK(dsv41_gemm_dgw_mask() == 0, "default mask not 0");
    CHECK(dsv41_kernels_use_gemm_dgw_mask(-1) == -1 && dsv41_gemm_dgw_mask() == 0, "mask -1 accepted");
    CHECK(dsv41_kernels_use_gemm_dgw_mask(16) == -1 && dsv41_gemm_dgw_mask() == 0, "mask 16 accepted");

    /* 2. build table matches the kernel table */
    for (int b = 0; b < PL_DGW_BUILDS; ++b) {
        const Dsv41GemmDgw *d = &dsv41_gemm_dgw[b];
        const Dsv41KernelInfo *k = &dsv41_kernels[K_GEMM_DGW0 + b];
        CHECK(k->block == d->block && k->lds == d->lds && k->karg_size == sizeof(GemmKargs) && k->blob, "kernel row %d", b);
        CHECK(d->lds <= 320u * 1024u && d->block % 32u == 0 && d->n % 32u == 0 && d->kp % 128u == 0, "build %d shape", b);
    }

    /* 3. off: byte-identical plans after a toggle */
    CHECK(dsv41_arena_init(&A, PL_MAX_M, dsv41_moe_tasks_bound(PL_MAX_M)) == 0, "arena init");
    for (size_t mi = 0; mi < nms; ++mi) {
        const uint32_t M = ms[mi];
        CHECK(dsv41_plan_step(&P0, M, fl_epi) == 0, "plan off M=%u", M);
        CHECK(dsv41_plan_check(&P0, &A, &why) == 0, "check off M=%u (%s)", M, why);
        for (uint32_t i = 0; i < P0.n; ++i) CHECK(!dsv41_kernel_is_dgw(P0.l[i].kernel), "off emitted dgw M=%u", M);
        CHECK(dsv41_kernels_use_gemm_dgw_mask(15) == 0 && dsv41_kernels_use_gemm_dgw_mask(0) == 0, "toggle");
        CHECK(dsv41_plan_step(&P1, M, fl_epi) == 0, "plan off2 M=%u", M);
        CHECK(memcmp(&P0, &P1, sizeof P0) == 0, "off plan changed after toggle M=%u", M);
    }

    /* 4. dispatch and kargs for every single-weight mask and the full mask */
    static Dsv41WRef W[PL_LAYERS + 4][W_COUNT];
    static uint8_t dummy[1 << 16];
    Dsv41Bind B;
    setup_bind(&B, W, dummy);
    const int masks[] = {1, 2, 4, 8, 15};
    for (size_t k = 0; k < sizeof masks / sizeof *masks; ++k) {
        const int mask = masks[k];
        for (size_t mi = 0; mi < nms; ++mi) {
            const uint32_t M = ms[mi];
            const int in_range = M >= PL_GEMM_DGW_MIN_M && M <= PL_GEMM_DGW_MAX_M;
            CHECK(dsv41_kernels_use_gemm_dgw_mask(0) == 0, "reset");
            CHECK(dsv41_plan_step(&P0, M, fl_epi) == 0, "plan ref M=%u", M);
            CHECK(dsv41_kernels_use_gemm_dgw_mask(mask) == 0, "set mask %d", mask);
            CHECK(dsv41_plan_step(&P1, M, fl_epi) == 0, "plan mask=%d M=%u", mask, M);
            CHECK(dsv41_plan_check(&P1, &A, &why) == 0, "check mask=%d M=%u (%s)", mask, M, why);
            for (int w = 0; w < 4; ++w) {
                const uint32_t want = in_range && (mask & (1 << w)) ? n_gemm(&P0, WTS[w]) : 0u;
                CHECK(want == 0 || want >= 4, "mask=%d M=%u weight %d: few reference GEMMs (%u)", mask, M, WTS[w], want);
                CHECK(n_dgw(&P1, WTS[w]) == want, "mask=%d M=%u weight %d: %u dgw of %u", mask, M, WTS[w], n_dgw(&P1, WTS[w]), want);
            }
            uint32_t comp_g[3] = {0, 0, 0};
            for (uint32_t i = 0; i < P1.n; ++i) {
                const Dsv41Launch *l = &P1.l[i];
                if (!dsv41_kernel_is_dgw(l->kernel)) continue;
                const Dsv41GemmDgw *d = &dsv41_gemm_dgw[l->kernel - K_GEMM_DGW0];
                CHECK(l->wt == d->wt && l->g_g == d->g && l->g_n == d->n && l->g_kp == d->kp && l->epi == d->epi &&
                      l->grid_wgs == d->grid && l->block == d->block && l->lds == d->lds && l->g_ks == 1 && !l->cluster,
                      "dgw packet M=%u wt=%u", M, l->wt);
                if (l->wt == W_COMP) ++comp_g[l->g_g];
                if (l->wt == W_WO_B) CHECK(l->lamport_slot < PL_LAMPORT_SLOTS && l->epi == 1, "WO_B push slot M=%u", M);
            }
            if (in_range && (mask & 2)) CHECK(comp_g[1] && comp_g[2], "W_COMP G=1 %u, G=2 %u launches", comp_g[1], comp_g[2]);

            uint32_t unbuilt = 0;
            CHECK(dsv41_kargs_build(&P1, &A, &B, KBUF, sizeof KBUF, KOFF, KGRID, &unbuilt, &why) == 0,
                  "kargs mask=%d M=%u (%s)", mask, M, why);
            for (uint32_t i = 0; i < P1.n; ++i) {
                const Dsv41Launch *l = &P1.l[i];
                if (!dsv41_kernel_is_dgw(l->kernel)) continue;
                GemmKargs ka;
                memcpy(&ka, KBUF + KOFF[i], sizeof ka);
                const int comp = l->wt == W_COMP;
                CHECK((uint64_t)(uintptr_t)ka.wp == W[l->wl][l->wt].a, "wp L=%u wt=%u", l->wl, l->wt);
                CHECK((uint64_t)(uintptr_t)ka.ws == W[l->wl][l->wt].b, "ws must be compact W[L][wt].b L=%u wt=%u", l->wl, l->wt);
                CHECK(ka.ws_g == (int64_t)(l->g_n / 32u) * (int64_t)(l->g_kp / 32u), "compact ws_g");
                CHECK(ka.kslices == 1 && ka.M == (int)M && ka.N == (int)l->g_n && ka.Kp == (int)l->g_kp && ka.groups == (int)l->g_g,
                      "kargs shape");
                CHECK(ka.x_g == (comp ? 0 : (int64_t)l->g_kp) && ka.ldx == (int)(comp ? l->g_kp : l->g_g * l->g_kp), "x layout wt=%u", l->wt);
                CHECK(comp ? (ka.ldy == (int)l->g_n && ka.y_g == (int64_t)A.max_m * l->g_n)
                           : (ka.ldy == (int)(l->g_g * l->g_n) && ka.y_g == (int64_t)l->g_n), "y layout wt=%u", l->wt);
                CHECK(ka.epi.mode == l->epi && (l->epi != 1 || (ka.epi.n_dst == 4 && ka.epi.dst_ld == 5120)) &&
                      (l->epi != 2 || (ka.epi.q && ka.epi.qs && ka.epi.q_ld == 2048 && ka.epi.qs_ld == 64)), "epi fields wt=%u", l->wt);
                CHECK(KGRID[i] == l->grid_wgs, "kgrid");
            }
        }
    }

    /* 5. without PL_FUSE_EPI only the plain builds run */
    CHECK(dsv41_kernels_use_gemm_dgw_mask(15) == 0, "set 15");
    CHECK(dsv41_plan_step(&P0, 42, fl_noepi) == 0 && dsv41_plan_check(&P0, &A, &why) == 0, "noepi M=42 (%s)", why);
    CHECK(n_dgw(&P0, W_WO_A) == 0 && n_dgw(&P0, W_WO_B) == 0, "noepi fused builds");
    CHECK(n_dgw(&P0, W_WQKV_A) == PL_LAYERS && n_dgw(&P0, W_COMP) > 0, "noepi plain builds wqkv_a=%u", n_dgw(&P0, W_WQKV_A));

    /* 6. negative plan_check and kargs mutations */
    CHECK(dsv41_plan_step(&P0, 42, fl_epi) == 0, "plan M=42");
    for (int w = 0; w < 4; ++w) {
        int idx = -1;
        for (uint32_t i = 0; i < P0.n; ++i) if (P0.l[i].wt == WTS[w] && dsv41_kernel_is_dgw(P0.l[i].kernel)) { idx = (int)i; break; }
        CHECK(idx >= 0, "find dgw weight %d", WTS[w]);
        if (idx < 0) continue;
        P1 = P0; P1.l[idx].lds += 16;
        CHECK(dsv41_plan_check(&P1, &A, &why) != 0, "bad lds accepted wt=%d", WTS[w]);
        P1 = P0; P1.l[idx].block = 64;
        CHECK(dsv41_plan_check(&P1, &A, &why) != 0, "bad block accepted wt=%d", WTS[w]);
        P1 = P0; P1.l[idx].cluster = 2;
        CHECK(dsv41_plan_check(&P1, &A, &why) != 0, "cluster accepted wt=%d", WTS[w]);
        P1 = P0; P1.l[idx].grid_wgs += 1;
        CHECK(dsv41_plan_check(&P1, &A, &why) != 0, "bad grid accepted wt=%d", WTS[w]);
        P1 = P0; P1.l[idx].epi ^= 1;
        CHECK(dsv41_plan_check(&P1, &A, &why) != 0, "bad epi accepted wt=%d", WTS[w]);
        P1 = P0; P1.l[idx].M = 16;
        CHECK(dsv41_plan_check(&P1, &A, &why) != 0, "M=16 accepted wt=%d", WTS[w]);
        P1 = P0; P1.l[idx].g_g ^= 3;
        CHECK(dsv41_plan_check(&P1, &A, &why) != 0, "other G accepted wt=%d", WTS[w]);
        P1 = P0; P1.l[idx].g_flags ^= PL_G_PLANAR;
        CHECK(dsv41_plan_check(&P1, &A, &why) != 0, "layout flags accepted wt=%d", WTS[w]);
        P1 = P0; P1.l[idx].grid_wgs += 1;
        uint32_t unbuilt = 0;
        CHECK(dsv41_kargs_build(&P1, &A, &B, KBUF, sizeof KBUF, KOFF, KGRID, &unbuilt, &why) != 0, "kargs bad grid accepted wt=%d", WTS[w]);
    }
    /* a disabled weight bit: the packet is refused */
    CHECK(dsv41_kernels_use_gemm_dgw_mask(15 & ~4) == 0, "clear WO_A bit");
    CHECK(dsv41_plan_check(&P0, &A, &why) != 0, "WO_A dgw accepted with its bit off");

    CHECK(dsv41_kernels_use_gemm_dgw_mask(0) == 0, "cleanup");
    printf("GEMM_DGW_%s (fails=%d)\n", fails ? "FAIL" : "OK", fails);
    return fails ? 1 : 0;
}
