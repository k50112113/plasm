/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * K_GEMM_DGW0.. in the executor (fake kfd, CPU only): DSV41_GEMM_PLANE guard, blob identity pinning (missing,
 * truncated, 1-bit flip, swapped builds), only the builds of the enabled weights loaded, executable kernarg memory
 * (the builds preload 28 kernarg dwords) and PUBLIC without them, and fake-kfd dispatch geometry per plan launch.
 *   test_engine_dgw WORK_DIR BLOB_DIR... */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include "dsv41_engine.h"
#include "fake_kfd.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { if (fails++ < 20) { printf("  FAIL " __VA_ARGS__); printf("\n"); } } } while (0)

#define VRAM_EXEC   0xF0000001u
#define VRAM_PUBLIC 0xB0000001u

static uint8_t *slurp(const char *p, size_t *sz) {
    FILE *f = fopen(p, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0) { fclose(f); return NULL; }
    uint8_t *b = malloc((size_t)n);
    if (!b || fread(b, 1, (size_t)n, f) != (size_t)n) { free(b); fclose(f); return NULL; }
    fclose(f);
    *sz = (size_t)n;
    return b;
}

static void write_file(const char *dir, const char *name, const uint8_t *b, size_t n) {
    char p[4096];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "wb");
    if (!f || fwrite(b, 1, n, f) != n || fclose(f)) { perror(p); exit(2); }
}

static void write_hdr(const char *dir, const char *name, uint32_t lds, uint32_t karg) {
    uint8_t b[512] = {0};
    const int64_t entry = 256;
    const uint16_t kp = 0x0408;
    memcpy(b, &lds, 4); memcpy(b + 8, &karg, 4); memcpy(b + 16, &entry, 8); memcpy(b + 56, &kp, 2);
    write_file(dir, name, b, sizeof b);
}

/* allocation flags by address */
static struct { void *p; uint32_t flags; } AL[4096];
static int n_al;
static void on_vram(void *p, uint64_t n, uint32_t flags) { (void)n; if (n_al < 4096) { AL[n_al].p = p; AL[n_al].flags = flags; ++n_al; } }
static uint32_t flags_of(const void *p) {
    for (int i = n_al - 1; i >= 0; --i) if (AL[i].p == p) return AL[i].flags;
    return 0;
}

static void bind_all(Dsv41Engine *e) {
    static Dsv41WRef W[PL_LAYERS + 4][W_COUNT];
    static uint8_t dummy[1 << 16];
    const uint64_t d = (uint64_t)(uintptr_t)dummy;
    for (int L = 0; L < PL_LAYERS + 4; ++L)
        for (int k = 0; k < W_COUNT; ++k) W[L][k] = (Dsv41WRef){d, d + 64, d + 128, d + 192};
    for (int r = 0; r < e->n_rank; ++r) {
        Dsv41Bind *b = &e->bind[r];
        b->w = (const Dsv41WRef (*)[W_COUNT])W;
        b->ws_n32k4 = NULL; /* native compact ws only */
        for (int L = 0; L < PL_LAYERS; ++L) {
            Dsv41Pool *p = &b->pool[L];
            p->swa_kv = p->swa_sc = p->comp_kv = p->comp_sc = p->prev_v = p->prev_g = d;
        }
        for (int c = 0; c < 3; ++c) b->csr[c].indptr_prefix = b->csr[c].indices_prefix = b->csr[c].indptr_extend = b->csr[c].indices_extend = d;
        for (int c = 0; c < 2; ++c) { b->csa2[c].emit = d; b->csa2[c].tail = d; }
        for (int i = 0; i < B_COUNT; ++i) if (!e->arena.size[i]) b->ext[i] = d;
    }
}

static int init(Dsv41Engine *e, char **dirs, const char **why) {
    return dsv41_engine_init(e, EN_RANKS, 96, PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE, 4096, (const char *const *)dirs, 1, why);
}

static void refuse(const char *what, char **dirs, const char *want) {
    fflush(stdout);
    const pid_t p = fork();
    if (!p) {
        static Dsv41Engine e;
        const char *why = "accepted";
        const int r = init(&e, dirs, &why);
        const int ok = r && strstr(why, want);
        printf("refused: %-28s (%s)%s\n", what, why, ok ? "" : " FAIL");
        fflush(stdout);
        _exit(ok ? 0 : 1);
    }
    int st = 1;
    waitpid(p, &st, 0);
    CHECK(WIFEXITED(st) && !WEXITSTATUS(st), "%s", what);
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const char *dir = argv[1], *why = "";
    static const size_t want_sz[PL_DGW_BUILDS] = {6992u, 5004u, 5000u, 12056u, 8212u};

    uint8_t *real[PL_DGW_BUILDS] = {0};
    size_t rsz[PL_DGW_BUILDS] = {0};
    for (int b = 0; b < PL_DGW_BUILDS; ++b) {
        for (int i = 2; i < argc && !real[b]; ++i) {
            char p[4096];
            snprintf(p, sizeof p, "%s/%s", argv[i], dsv41_kernels[K_GEMM_DGW0 + b].blob);
            real[b] = slurp(p, &rsz[b]);
        }
        CHECK(real[b] && rsz[b] == want_sz[b], "real %s not found or wrong size (%zu)", dsv41_kernels[K_GEMM_DGW0 + b].blob, rsz[b]);
        if (!real[b]) return 1;
    }

    char *only_work[2] = {argv[1], NULL};
    write_hdr(dir, "k_dsv41_gemm_mxfp8_m16x32_inreg.bin", dsv41_kernels[K_GEMM_M1].lds, 216);
    write_hdr(dir, "k_dsv41_gemm_mxfp8_m2_kw4_plane.bin", dsv41_kernels[K_GEMM_M2].lds, 216);
    write_hdr(dir, "k_dsv41_gemm_mxfp8_m4_kw4_plane.bin", dsv41_kernels[K_GEMM_M4].lds, 216);
    write_hdr(dir, "k_dsv41_gemm_mxfp8_m6_kw4_plane.bin", dsv41_kernels[K_GEMM_M6].lds, 216);
    write_hdr(dir, "k_dsv41_gemm_mxfp8_big2d.bin", PL_GEMM_BIG2D_LDS, 216);

    CHECK(!dsv41_kernels_use_gemm_dgw_mask(15), "mask 15");
    refuse("DSV41_GEMM_PLANE off", argv + 1, "gemm_dgw requires gemm_plane");

    dsv41_engine_use_gemm_plane(1);
    dsv41_kernels_use_gemm_m16_inreg(1); dsv41_engine_use_gemm_m16_inreg(1);
    dsv41_kernels_use_gemm_big2d(1); dsv41_engine_use_gemm_big2d(1);

    /* only WORK_DIR: the builds are missing, then wrong, one at a time */
    refuse("missing dgw blob", only_work, "(DSV41_GEMM_DGW)");
    for (int b = 0; b < PL_DGW_BUILDS; ++b) write_file(dir, dsv41_kernels[K_GEMM_DGW0 + b].blob, real[b], rsz[b]);
    write_file(dir, dsv41_kernels[K_GEMM_DGW0 + PL_DGW_WO_B].blob, real[PL_DGW_WO_B], rsz[PL_DGW_WO_B] - 4);
    refuse("truncated wo_b image", only_work, "wrong gemm dgw image");
    uint8_t *flip = malloc(rsz[PL_DGW_WO_B]);
    memcpy(flip, real[PL_DGW_WO_B], rsz[PL_DGW_WO_B]);
    flip[512] ^= 1u;
    write_file(dir, dsv41_kernels[K_GEMM_DGW0 + PL_DGW_WO_B].blob, flip, rsz[PL_DGW_WO_B]);
    free(flip);
    refuse("1-bit flipped wo_b image", only_work, "wrong gemm dgw image");
    write_file(dir, dsv41_kernels[K_GEMM_DGW0 + PL_DGW_WO_B].blob, real[PL_DGW_WO_B], rsz[PL_DGW_WO_B]);
    /* the G=1 compressor build under the G=2 name (same LDS and block: only the pin tells them apart) */
    write_file(dir, dsv41_kernels[K_GEMM_DGW0 + PL_DGW_COMP_G2].blob, real[PL_DGW_COMP_G1], rsz[PL_DGW_COMP_G1]);
    refuse("swapped comp builds", only_work, "wrong gemm dgw image");
    write_file(dir, dsv41_kernels[K_GEMM_DGW0 + PL_DGW_COMP_G2].blob, real[PL_DGW_COMP_G2], rsz[PL_DGW_COMP_G2]);

    /* one weight bit: only its build is loaded, kernargs are executable */
    {
        static Dsv41Engine e1;
        CHECK(!dsv41_kernels_use_gemm_dgw_mask(8), "mask 8");
        fake_on_vram_flags = on_vram; n_al = 0;
        CHECK(init(&e1, argv + 1, &why) == 0, "engine init mask 8 (%s)", why);
        for (int b = 0; b < PL_DGW_BUILDS; ++b)
            CHECK((e1.kern[K_GEMM_DGW0 + b].code[0] != NULL) == (b == PL_DGW_WO_B), "mask 8 loaded build %d", b);
        for (int r = 0; r < e1.n_rank; ++r) CHECK(flags_of(e1.kargs[r]) == VRAM_EXEC, "mask 8 kargs rank %d flags %#x", r, flags_of(e1.kargs[r]));
        dsv41_engine_fini(&e1);
    }
    /* off: PUBLIC kernargs, nothing loaded */
    {
        static Dsv41Engine e0;
        CHECK(!dsv41_kernels_use_gemm_dgw_mask(0), "mask 0");
        n_al = 0;
        CHECK(init(&e0, argv + 1, &why) == 0, "engine init off (%s)", why);
        for (int b = 0; b < PL_DGW_BUILDS; ++b) CHECK(e0.kern[K_GEMM_DGW0 + b].code[0] == NULL, "off loaded build %d", b);
        for (int r = 0; r < e0.n_rank; ++r) CHECK(flags_of(e0.kargs[r]) == VRAM_PUBLIC, "off kargs rank %d flags %#x", r, flags_of(e0.kargs[r]));
        dsv41_engine_fini(&e0);
    }

    /* all four weights: full fake-kfd steps on all ranks, one packet per plan launch of a build */
    CHECK(!dsv41_kernels_use_gemm_dgw_mask(15), "mask 15");
    n_al = 0;
    static Dsv41Engine e;
    CHECK(init(&e, argv + 1, &why) == 0, "engine init (%s)", why);
    for (int b = 0; b < PL_DGW_BUILDS; ++b) {
        for (int g = 0; g < e.n_gpu; ++g) CHECK(e.kern[K_GEMM_DGW0 + b].code[g] != NULL, "build %d not loaded gpu %d", b, g);
        CHECK(e.kern[K_GEMM_DGW0 + b].lds == dsv41_gemm_dgw[b].lds && e.kern[K_GEMM_DGW0 + b].karg == 216, "build %d header", b);
    }
    bind_all(&e);
    const uint32_t ms[] = {16, 17, 24, 42, 64, 96};
    for (size_t mi = 0; mi < sizeof ms / sizeof *ms; ++mi) {
        const uint32_t M = ms[mi];
        const uint32_t c_before = fake_n;
        CHECK(dsv41_engine_step(&e, M, &why) == 0, "step M=%u (%s)", M, why);
        uint32_t seen = 0, want = 0;
        for (int r = 0; r < e.n_rank; ++r)
            for (uint32_t i = 0; i < e.plan[r].n; ++i) want += dsv41_kernel_is_dgw(e.plan[r].l[i].kernel);
        for (uint32_t i = c_before; i < fake_n; ++i) {
            const FakeEnq *fc = &fake_log[i];
            for (int b = 0; b < PL_DGW_BUILDS; ++b) {
                if (fc->desc != e.kern[K_GEMM_DGW0 + b].code[fc->gpu]) continue;
                ++seen;
                const Dsv41GemmDgw *d = &dsv41_gemm_dgw[b];
                CHECK(fc->block_x == d->block && fc->lds == d->lds && fc->grid_x == d->grid * d->block,
                      "packet M=%u build %d blk=%u lds=%u gx=%u", M, b, fc->block_x, fc->lds, fc->grid_x);
                int in_kargs = 0;
                for (int r = 0; r < e.n_rank; ++r)
                    in_kargs |= (uint8_t *)fc->karg >= e.kargs[r] && (uint8_t *)fc->karg < e.kargs[r] + e.kargs_cap;
                CHECK(in_kargs, "packet M=%u build %d: kernargs outside the executable block", M, b);
            }
        }
        CHECK(M < PL_GEMM_DGW_MIN_M ? want == 0 : want >= (uint32_t)e.n_rank * 3u * PL_LAYERS, "M=%u plan dgw launches %u", M, want);
        CHECK(seen == want, "M=%u dgw dispatches=%u want=%u", M, seen, want);
    }
    for (int r = 0; r < e.n_rank; ++r) CHECK(flags_of(e.kargs[r]) == VRAM_EXEC, "kargs rank %d flags %#x", r, flags_of(e.kargs[r]));
    for (int b = 0; b < PL_DGW_BUILDS; ++b) free(real[b]);

    printf("ENGINE_DGW_%s (fails=%d)\n", fails ? "FAIL" : "OK", fails);
    return fails ? 1 : 0;
}
