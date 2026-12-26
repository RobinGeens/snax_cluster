# SNAX Program Dataflow Reference

> **All pages:**
> **README (this page)** ·
> [1. OS-core kernels](01_oscore_kernels.md) ·
> [2. IS-core kernels](02_iscore_kernels.md) ·
> [3. SIMD / RMSNorm kernels](03_simd_kernels.md) ·
> [4. Mamba main](04_mamba_main.md) ·
> [5. FFT family](05_fft.md) ·
> [6. EinFFT MLP](06_einfft_mlp.md) ·
> [7. VMamba SS2D](07_vmamba.md) ·
> [8. Performance optimization](08_performance_optimization.md) ·
> [9. Async tiling](09_async_tiling.md) ·
> [Memory simulator](../../target/snitch_cluster/sim/docs/memsim.md) (simulator internals) ·
> [12. SUC async](12_suc_async.md) ·
> [13. SUC carry](13_suc_carry.md) ·
> [14. RMSNorm tiled](14_rmsnorm_tiled.md) ·
> [15. p2-carry](15_p2_carry.md) ·
> [20. Bank-conflict-free double GEMM](20_double_gemm_conflict_free.md) ·
> [21. Conv downsample (im2col GEMM)](21_conv_downsample.md) ·
> [23. Add tiled](23_add_tiled.md)

This folder describes, for every program under
[target/snitch_cluster/sw/apps/](../../target/snitch_cluster/sw/apps/), the
high-level dataflow: the order of accelerator stages, the tiling axis (and
why), and which buffers are reused vs. tiled between stages.

For byte-level tensor layouts see
[../../../chisel-ssm/docs/memory_layouts/](../../../chisel-ssm/docs/memory_layouts/README.md);
for the exact streamer/CSR programming see the program sources.

## App index

### GEMM building blocks

| App | What it does | Detail |
| --- | --- | :---: |
| `osgemm` | Single-shot OS-core `D = A·B` (ConvFormat output) | [1](01_oscore_kernels.md) |
| `osgemm-tiled` | OS-core-only GEMM over activation chunks × weight tiles, the weights or the activations resident, each operand read from L3 as few times as the TCDM allows (the energy counterpart of `double-gemm-conflict-free`, `isgemm-tiled` and `conv-downsample`) | [1](01_oscore_kernels.md) |
| `isgemm` | Single-shot IS-core `D = C + A·B` (psum read-back) | [2](02_iscore_kernels.md) |
| `isgemm-tiled` | IS GEMM, `K`-axis accumulating tiles | [2](02_iscore_kernels.md) |
| `is-osgemm` | OS + IS GEMM concurrently in one un-tiled `IS_OSGEMM` kernel *(inactive)* | [2](02_iscore_kernels.md) |
| `is-osgemm-tiled` | Same, dInner-tiled and double-buffered | [2](02_iscore_kernels.md) |
| `double-gemm-conflict-free` | `is-osgemm-tiled`'s parallel OS+IS GEMMs with a bank-partitioned skip-128 layout (OS → banks 0-15, IS → banks 16-31), eliminating cross-core bank contention | [20](20_double_gemm_conflict_free.md) |
| `conv-downsample` | 3×3 stride-2 Conv2d (SiMBA downsample) as an im2col GEMM, IS-core tiled over the reduction axis `dModel = 9·Cin` | [21](21_conv_downsample.md) |

### SIMD / normalization

| App | What it does | Detail |
| --- | --- | :---: |
| `simd` | Coverage test of every BF16 / FP8 SIMD op | [3](03_simd_kernels.md) |
| `rmsnorm` | RMSNorm fused into 6 SIMD launches | [3](03_simd_kernels.md) |
| `rmsnorm-tiled` | RMSNorm seqLen-tiled for long sequences (per-launch overhead dominated) | [14](14_rmsnorm_tiled.md) |
| `batchnorm` | Folded BatchNorm + ReLU (`ReLU(x·scale + shift)`) in 2 SIMD passes; SegFormer ConvModule tail | [3](03_simd_kernels.md) |
| `add-tiled` | Element-wise FP8 add of two large tensors, tiled and double-buffered; merges the two scan directions of a bidirectional Mamba block | [23](23_add_tiled.md) |

### Mamba main

| App | What it does | Detail |
| --- | --- | :---: |
| `main` | Mamba block, P1 → P2, un-tiled | [4](04_mamba_main.md) |
| `main-full` | `main` with full-size params | [4](04_mamba_main.md) |
| `main-tiled` | Both P dInner-tiled (`x`/`z`/`y` staged via L3) | [4](04_mamba_main.md) |
| `main-tiled-unfused` | `main-tiled` without layer fusion: P2 as three passes (OS-core, Switch-core and SUC, IS-core) over all tiles, `z` and `y` through L3 | [4](04_mamba_main.md) |
| `main-tiled-oscore` | `main-tiled` + async L-tiling of `oscore_in` (input ring) | [4](04_mamba_main.md) · [9](09_async_tiling.md) |
| `main-tiled-iscore` | `main-tiled` + async L-tiling of the IS-core output psum of P1 (P2 is still in full) | [9](09_async_tiling.md) |
| `P1-tiled-D` | P1 alone, dInner-tiled | [4](04_mamba_main.md) |
| `P2-tiled-D` | P2 alone, dInner-tiled | [4](04_mamba_main.md) |
| `suc-only` | Stand-alone SUC probe / `BC` bank-conflict demo | [4](04_mamba_main.md) |
| `SUC-tiled` | SUC only, dInner-tiled | [4](04_mamba_main.md) |
| `suc-async` | SUC only, async rings on `BC`, `x`, `z`, `y` (`dt` full) | [12](12_suc_async.md) |
| `suc-carry` | SUC only, L-tiled with on-chip state carry (no `BC` ring); double-buffered | [13](13_suc_carry.md) |
| `p2-carry` | Full P2 sequence-tiled with SSM state carry (no async rings) + fused output projection | [15](15_p2_carry.md) |

### FFT

| App | What it does | Detail |
| --- | --- | :---: |
| `fft` | 2-way EinFFT partitioned DFT | [5](05_fft.md) |
| `fft-tiled` | 2-way DFT, Phase A dModel-tiled + Phase B K-tiled | [5](05_fft.md) |
| `fft-3way` | 3-way partitioned DFT | [5](05_fft.md) |
| `fft-3way-tiled` | 3-way DFT, outer dModel-tile + inner l3-tile loop (`L3 > seqLenUnroll`), all on-chip | [5](05_fft.md) |
| `fft-3way-L8` | 3-way DFT with a factor-8 axis (`L3 < seqLenUnroll`), via `m3` padding | [5](05_fft.md) |
| `fft-4way` | 4-way partitioned DFT (kernel-validation harness, every buffer resident) | [5](05_fft.md) |

### EinFFT MLP

| App | What it does | Detail |
| --- | --- | :---: |
| `einfft` | Un-tiled 2-layer EinFFT MLP (OS-core matmuls + SIMD fuse) | [6](06_einfft_mlp.md) |
| `einfft-tiled` | Same, OS-core **N-axis** tiled (per-tile SIMD fuse) | [6](06_einfft_mlp.md) |
| `einfft-tiled-is-osgemm` | Splits the 4 matmuls by complex side across OS + IS cores (`IS_OSGEMM`) | [6](06_einfft_mlp.md#69-dual-core-variant-einfft-tiled-is-osgemm) |
| `einfft-double-conflictfree` | Same, with the skip-128 bank partition (OS real side → banks 0-15, IS imag side → banks 16-31) so the two cores' GEMM streamers never collide, and all four matmuls of a branch in one launch; runs `dModel=96` | [20](20_double_gemm_conflict_free.md#the-same-partition-applied-to-einfft-mlp) |

### VMamba SS2D

| App | What it does | Detail |
| --- | --- | :---: |
| `vmamba` | Full SS2D forward (K=4 cross-scan → per-dir P1/P2 → cross-merge → RMSNorm) | [7](07_vmamba.md) |
| `vmamba-tiled` | dInner-tiled SS2D (single P1 → P2 pass) | [7](07_vmamba.md) |

### Microbenchmarks / diagnostics

| App | What it does | Detail |
| --- | --- | :---: |
| `nop` | 1024 `nop`s — boot / baseline sanity test | — |
| `core-burner` | Runs a hardcoded mode that drives only the compute cores in isolation (activity probe) | — |
| `streamer-burner` | Runs a hardcoded mode that drives only the streamers in isolation (activity probe) | — |

## Cardinal rules

These constraints are baked into the hardware and shape every program.

1. **Loop order is fixed.** OS-core uses `N_M_K`, IS-core uses `K_M_N`,
   Switch-core uses `N_M_K`. You cannot pick another order.
2. **OS-core output and Switch-core input are always in ConvFormat** — the
   reshuffle happens inside the chip, not in software.
3. **IS-core output bytes are sized as the accumulator type (BF16).** When
   FP8 requant is on, the FP8 value lives in the low byte of each BF16 slot.
4. **The IS-core requantizes on its last K iteration.** This is the reason
   accumulating tiled IS GeMMs must tile K, not N: tiling N puts a fake
   last-iteration in every tile and corrupts the requant timing.
5. **Inter-stage byte reorders must be folded into streamer programming.**
   Scalar reorders over TCDM via Snitch are too slow; the only exception is
   `fft-4way`'s `reorder2` validation harness.
6. **Padding is the programmer's responsibility** unless an explicit hardware
   helper does it (e.g., `ISGEMM_SQ` pads the input internally; the weight
   must still be pre-padded).

## Recurring patterns

**Tiled-and-accumulating** (used in every IS-core-accumulating tiled program).
The accumulator stays FULL in TCDM and is updated in place across tiles.
Non-final tiles skip the requant; the final tile applies it. This works on K
but not on N (see rule 4).

**Multi-stage pipeline.** A `nb_tiles + (NB_STAGES − 1)` iteration loop fires
DMA-in for tile `i`, compute for tile `i−1`, and (where relevant) DMA-out for
tile `i−2` in lockstep, with the DM core and compute core 0 working in
parallel. The compute streamer is configured once with per-tile bounds; only
the moving base pointers change per tile.

**On-chip forwarding and cross-phase buffer reuse** are specific to the Mamba
block (which hops are true TCDM-bypass wires vs. gauge-paced TCDM round-trips,
and which buffers carry over between phases) — see [4. Mamba main](04_mamba_main.md).
