# Fused TP4 mHC on gfx1250

Build all four variants from [one ASM source](kernels/dsv41f_mhc_post_pre_cluster.s)
with `make -f Mhc.mk mhc`. Use `mhc-small` for TG1 and TG4 or
`mhc-cluster` for TG16 and its tail variant. The server defaults to its existing kernels.

## Server dispatch

From the engine directory, build the blobs and P2 server, then enable the
override before starting the server with the usual model and blob paths.

```sh
make -C host blobs
make -C host/serve dsv41_server_p2
source host/serve/c64_env.sh
export DSV41_MHC_ASM=1
```

Include this engine’s `build/` directory in `--blobs`. The C64 preset sets
`DSV41_SEAM_PUSH=1`, which the override requires along with cluster packets.
Unset `DSV41_MHC_ASM` or set it to 0 to restore the default on restart.

The override selects BF16 weights and preserves the producer barrier for
the 77 ordinary middle seams. First, final and split Engram launches keep
their existing paths. Use TG1 for M ≤ 16, TG4 for multiples of four from
20 through 96, and TG16 elsewhere with the tail blob for partial tiles.
These initial thresholds are provisional.

## Performance

Four-GPU TP4 middle seam with ST16 and zero_src=1. Each entry is the
median of 1,536 consumer launches across two sweeps. The producer
synchronizes before timing, so these results exclude push and arrival
skew. Bandwidth counts logical payload bytes, including inbox reset
and one copy of the weights, divided by runtime.

| M | C64 baseline | Baseline µs | ASM | ASM µs | ASM TB/s | Latency reduction |
|---:|---|---:|---|---:|---:|---:|
| 16 | TG1 v2 FP32 | 6.330 | TG1 | 5.008 | 0.805 | 20.9% |
| 96 | TG4C v7 BF16 | 6.690 | TG4 | 6.169 | 3.114 | 7.8% |
| 512 | SEAM16 N2 BF16 | 16.345 | TG16 | 14.822 | 6.623 | 9.3% |

All ASM variants use BF16 projection weights. At M=16 the relative
gate error against the FP32 fixture was 0.001486 for ASM and 1.50e-7
for TG1 v2. The three measurements do not establish crossover sizes.

## Inputs

Use [Dsv41HcSeamArgs](hc/hc_src/dsv41_hc_seam.h) with src_kind =
HC_SRC_LAMPORT, n_src = 4, src_ld = 5120 and sinkhorn_iters = 20.
Set src[0..3] to four distinct, writable BF16 [M,5120] inboxes.
Initialize every 16-bit slot to 0x8000 and clear lamport_err.
Producers must canonicalize negative zero to positive zero as in
[the push kernel](hc/hc_src/dsv41_ar_push.cpp). Discard results if
lamport_err is set. Provide separate R and S buffers [M,4,5120],
FP32 coef_in and coef_out [M,24], base, scale, norm_w, xb, xn, xq and xs.

## Math and dependencies

For one token, let O be the BF16 sum of the four inboxes, R the four incoming residual vectors and (pre, post, C) the **incoming** 4 + 4 + 16 coefficients. C indexes input stream first. B denotes BF16 rounding. Accumulate in FP32.

```text
R, O, post, C ──► S ──┬──► residual output for the next seam
                      ├──► flatten(S) × Wᵀ ─► 24 partial projections ─┐
                      ├──► sum(S²) ───────────────────────────────────┴─► normalized logits ─► next gates
                      └──► pre-weighted sum ─► xb ─┬─► sum(xb²) ─┐
                                                   └─────────────┴─► RMSNorm with γ ─► xn ─► xq, xs
```

```text
O[d]   = B(Σᵣ inbox[r,d])
S[k,d] = B(post[k] O[d] + Σᵢ C[i,k] R[i,d])
xb[d]  = B(Σₖ pre[k] S[k,d])
z[j]   = Σ_(k,d) S[k,d] W[j,5120k+d] / sqrt(Σ_(k,d) S[k,d]² / 20480 + norm_eps)
xn[d]  = B(γ[d] (xb[d] / sqrt(Σ_d xb[d]² / 5120 + norm_eps)))
```

Use the rounded S for both projection and xb, and the rounded xb for its square sum. Moving the scalar normalization after projection avoids materializing normalized S. **xn never waits for the next gates.** The two branches gather their partials after a cluster barrier.

For gate index j, form a[j] = scale[group] × z[j] + base[j]. Groups 0, 1 and 2 cover indices 0–3, 4–7 and 8–23 respectively.

- Next pre is sigmoid(a[0:4]) + hc_eps. Next post is 2 × sigmoid(a[4:8]).
- Reshape a[8:24] row-major to 4 × 4. Subtract each row maximum, exponentiate, divide by the row sum and add hc_eps. Normalize columns once, then perform 19 row/column cycles. Each subsequent normalization divides by the corresponding sum plus hc_eps. This is the 20-iteration Sinkhorn convention used by the kernel.

## Launch contract

The GPU fixture runner supports 1 through 4096 rows. M=0 needs no dispatch.
Keep four distinct writable inboxes and set M in the 216-byte argument block.
Do not pad or round up M in the arguments or in the push. Only the grid
rounds up. For each batch choose one blob before enqueueing.

| TG | Valid M | Blob under build/ | LDS bytes per WG |
|---:|---|---|---:|
| 1 | Any positive M | `dsv41f_mhc_post_pre_small_tg1.bin` | 60672 |
| 4 | Multiple of 4 | `dsv41f_mhc_post_pre_small_tg4.bin` | 73728 |
| 16 | Multiple of 16 | `dsv41f_mhc_post_pre_cluster.bin` | 122368 |
| 16 | Other positive M | `dsv41f_mhc_post_pre_cluster_tail.bin` | 122368 |

Only the TG16 tail variant includes
the MHC_TAIL guards. Its partial cluster skips inactive inbox, residual and
coefficient loads and all corresponding global stores. It zeroes padded S
rows in LDS, clamps inactive norm gathers to the last valid row, and masks
record, scale and gate writes. All ten groups still reach the cluster
barriers. The aligned binary is byte-identical to the original 20,524-byte
M512 build. M512 still dispatches 320 workgroups without any tail checks.

- Supply fn as contiguous row-major BF16 [24][20480], rounded once from FP32.
  xn is mandatory and must be disjoint
  from the other outputs. The cluster does not use part or counters.
- Launch ten groups of 256 threads per cluster. Set `clusters = (M + TG - 1) / TG`
  using integer division. Pass `clusters * 10 * 256, 256u | (10u << 16), LDS`
  after the kernarg pointer in KFD enqueue.
  Validate shape, pointers and 20 Sinkhorn iterations on the host.

## GPU tests

Run on an idle GPU from this directory. The runner selects the sibling
`_tail.bin` automatically for partial tiles. The BF16 gate error limit
relative to the FP32 fixture peak is 0.005.

```sh
make -f Mhc.mk mhc
cd hc/hc_test
make test_hc_gpu libhcseam_cpu.so ../hc_build/k_dsv41_ar_push.bin
python3 -B check_mhc_cluster.py
```

For an existing fixture run
`./test_hc_gpu ../../build/dsv41f_mhc_post_pre_cluster.bin CASE.bin --mhc-cluster --push ../hc_build/k_dsv41_ar_push.bin`.
For a small blob, use its path and append `--tg 1` or `--tg 4`.
Append `--dry` to validate inputs without GPU access.

## Work distribution

Group g owns columns 512g through 512g+511 for all TG tokens.

### TG1 and TG4

Waves i and i+4 each process half of token i, eight columns per lane.
TG1 uses waves 0 and 4 for input and output. All eight waves participate
in projection and synchronization. Repeat live S rows for unused WMMA
rows. The tensor rings start at LDS byte 4352 × TG. Wave zero reduces
the projection tiles and publishes the partials. After the second cluster
barrier, wave zero in group g computes gates for token g when g < TG.

### TG16

A cluster owns 16 tokens.
Wave w starts at local token 4(w mod 4) and local column 256 floor(w/4).
Each lane handles eight adjacent columns. Two rows of inbox and residual
loads occupy v16–79. Coefficients occupy v144–191. The four input ranks
are checked across all 32 BF16 elements per lane per row before reset.
Interleave four independent FP32 inbox sums using BF16 mixed FMAs with
unit multiplier. Unpack each residual pair once for four output streams.
Keep product and sum rounding separate. Keep xb in v80–95 through both
cluster barriers while also writing the ABI output.

| LDS byte range, end exclusive | Contents |
|---|---|
| 0–66048 | 16 S rows, 4128 bytes per row |
| 66048–121344 | Eight wave-private rings, two 24 × 72 BF16 buffers each |
| 121344–122368 | Two blocks × four octets × 16 tokens × two FP32 sums |

For projection, wave w owns residual stream w mod 4 and hidden block
floor(w/4). Issue two K64 tensor loads before receive. Each K64 block
uses two K32 steps, each with two 16×16×32 WMMAs. Lane r mod 16 reads
one token and weight rows r mod 16 and 16+(r mod 8). The high half-wave
takes the second 16 K elements. Retire LDS reads before refilling a slot.
The completed ring holds a 16×24 FP32 tile. The first four waves reduce
the eight tiles in stream order within each hidden block. Each token has
ten 128-byte records at the start of its xn row. The first cluster barrier
publishes records and the second protects outstanding reads before xn reuse.
Every wave normalizes its four tokens and emits MXFP8 and packed scales.
Wave zero handles Sinkhorn for local tokens g and, when valid, g+10.

### Interleaving square sums with WMMA

Use v_add_f32_dpp with DPP8 to broadcast and accumulate in one instruction.
Finish tokens 0–2 immediately. For token 3, retain S and xb square sums
in v128–135 across the first WG barrier. Only S feeds the projection.
In each K64 block, issue four independent FP32 adds before the first
LDS wait and four after each of the first three WMMAs. This schedules
64 adds across the projection without changing the lane summation order.
Publish the final two sums before the second WG barrier. The kernel uses
192 VGPRs, 122368 LDS bytes and 2790 static instructions.

### Current forwarding schedule

Keep the WMMA interleaving above. Use five parallel packed signed minima
and a two-level merge for the 16 inbox words. After rounding S, schedule
four independent column pairs together for both square sums and xb.
Keep the FP32 order within each sum. Reuse v96–103 after the xsq reduction
for eight RMSNorm products, then convert by stage. Wave zero interleaves
the two projection accumulators with the S norm over all ten records.
This keeps the same 2790 instructions, 192 VGPRs and 122368 LDS bytes.
