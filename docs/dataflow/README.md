# SNAX Program Dataflow Reference

This folder describes, for every program under
[target/snitch_cluster/sw/apps/](../../target/snitch_cluster/sw/apps/), the
high-level dataflow: the order of accelerator stages, the tiling axis (and
why), and which buffers are reused vs. tiled between stages.

For byte-level tensor layouts see
[../../../chisel-ssm/docs/memory_layouts/](../../../chisel-ssm/docs/memory_layouts/README.md);
for the exact streamer/CSR programming see the program sources.

## Pages

Each concept is explained on one page, and the other pages link to it.

| Page | Explains |
| --- | --- |
| [1. OS-core kernels](01_oscore_kernels.md) | the L3-minimal schedule of `osgemm-tiled` |
| [2. IS-core kernels](02_iscore_kernels.md) | tiling along the reduction axis `K` |
| [3. SIMD, RMSNorm and BatchNorm kernels](03_simd_kernels.md) | the RMSNorm chain, the BatchNorm pass |
| [4. Mamba main](04_mamba_main.md) | the two Mamba phases, their tensors and buffer sharing, the skewed Phase 2 launches |
| [5. FFT family](05_fft.md) | the launches of the partitioned DFT, zero psum sources, stale pad beats |
| [6. EinFFT MLP](06_einfft_mlp.md) | ConvFormat throughout, concatenated OS-core launches, the SIMD fuse |
| [7. VMamba SS2D](07_vmamba.md) | the four scan directions around the Mamba phases |
| [8. Performance optimization](08_performance_optimization.md) | the pipelined loop, CSR preloading, start and wait sequences |
| [9. Async tiling](09_async_tiling.md) | the async ring: pacing, lead margin, sequencing |
| [12. SUC async](12_suc_async.md) | several rings on one gauge |
| [13. SUC carry](13_suc_carry.md) | carrying the SSM state from one launch to the next |
| [14. RMSNorm tiled](14_rmsnorm_tiled.md) | the folded RMSNorm passes with a residual |
| [15. p2-carry](15_p2_carry.md) | Phase 2 over a long sequence, channel slices, the bank split |
| [20. Double GEMM, bank-conflict-free](20_double_gemm_conflict_free.md) | the skip-128 bank partition |
| [21. Conv downsample](21_conv_downsample.md) | a strided convolution as an im2col GEMM |
| [22. AGU XOR bank swizzle](22_agu_xor_swizzle.md) | the address remap and pre-swizzled buffers |
| [23. Add tiled](23_add_tiled.md) | the element-wise add of large tensors |
| [Memory simulator](../../target/snitch_cluster/sim/docs/memsim.md) | the internals of `memsim` |

## App index

### GEMM building blocks

| App | What it does | Detail |
| --- | --- | :---: |
| `osgemm` | Single-shot OS-core `D = A·B` | [1](01_oscore_kernels.md) |
| `osgemm-tiled` | OS-core GEMM over activation chunks × weight tiles, with as little L3 traffic as the TCDM allows | [1](01_oscore_kernels.md) |
| `isgemm` | Single-shot IS-core `D = C + A·B` | [2](02_iscore_kernels.md) |
| `isgemm-tiled` | IS-core GEMM, tiled along `K` | [2](02_iscore_kernels.md) |
| `is-osgemm` | An OS-core and an IS-core GEMM in one un-tiled launch | [2](02_iscore_kernels.md) |
| `is-osgemm-tiled` | Same, dInner-tiled and double-buffered | [2](02_iscore_kernels.md) |
| `double-gemm-conflict-free` | `is-osgemm-tiled` with the buffers of each core in their own half of the banks | [20](20_double_gemm_conflict_free.md) |
| `conv-downsample` | 3×3 stride-2 Conv2d (SiMBA downsample) as an im2col GEMM on the IS-core | [21](21_conv_downsample.md) |

### SIMD / normalization

| App | What it does | Detail |
| --- | --- | :---: |
| `simd` | Coverage test of every BF16 / FP8 SIMD op | [3](03_simd_kernels.md) |
| `rmsnorm` | RMSNorm in five SIMD launches | [3](03_simd_kernels.md) |
| `rmsnorm-tiled` | RMSNorm plus residual, seqLen-tiled for long sequences | [14](14_rmsnorm_tiled.md) |
| `batchnorm` | Folded BatchNorm + ReLU in one SIMD launch | [3](03_simd_kernels.md) |
| `add-tiled` | Element-wise FP8 add of large tensors, tiled and double-buffered | [23](23_add_tiled.md) |

### Mamba main

| App | What it does | Detail |
| --- | --- | :---: |
| `main` | Mamba block, P1 → P2, un-tiled | [4](04_mamba_main.md) |
| `main-full` | `main` with full-size params | [4](04_mamba_main.md) |
| `main-tiled` | Both phases dInner-tiled | [4](04_mamba_main.md#main-tiled) |
| `main-tiled-unfused` | `main-tiled` without layer fusion in P2 | [4](04_mamba_main.md#main-tiled-unfused) |
| `main-tiled-oscore` | `main-tiled` with `oscore_in` in an async ring | [9](09_async_tiling.md) |
| `main-tiled-iscore` | `main-tiled` with the P1 IS-core psum in an async ring | [9](09_async_tiling.md#output-side-ring-psum) |
| `P1-tiled-D` | P1 alone, dInner-tiled | [4](04_mamba_main.md#phase-and-core-isolation-apps) |
| `P2-tiled-D` | P2 alone, dInner-tiled | [4](04_mamba_main.md#phase-and-core-isolation-apps) |
| `suc-only` | Stand-alone SUC probe | [4](04_mamba_main.md#phase-and-core-isolation-apps) |
| `SUC-tiled` | SUC only, dInner-tiled | [4](04_mamba_main.md#phase-and-core-isolation-apps) |
| `suc-async` | SUC only, with `BC`, `x`, `z` and `y` in async rings | [12](12_suc_async.md) |
| `suc-carry` | SUC only, L-tiled with state carry | [13](13_suc_carry.md) |
| `p2-carry` | P2 L-tiled with state carry, plus the output projection | [15](15_p2_carry.md) |

### FFT

| App | What it does | Detail |
| --- | --- | :---: |
| `fft` | 2-way partitioned DFT | [5](05_fft.md) |
| `fft-tiled` | 2-way DFT, first phase dModel-tiled, second phase K-tiled | [5](05_fft.md) |
| `fft-3way` | 3-way partitioned DFT | [5](05_fft.md) |
| `fft-3way-tiled` | 3-way DFT, run per dModel slice | [5](05_fft.md) |
| `fft-3way-L8` | 3-way DFT with a factor-8 axis | [5](05_fft.md) |
| `fft-4way` | 4-way partitioned DFT, for kernel validation | [5](05_fft.md) |

### EinFFT MLP

| App | What it does | Detail |
| --- | --- | :---: |
| `einfft` | Un-tiled 2-layer EinFFT MLP (OS-core matmuls + SIMD fuse) | [6](06_einfft_mlp.md) |
| `einfft-tiled` | Same, tiled along the output channels | [6](06_einfft_mlp.md#64-einfft-tiled) |
| `einfft-tiled-is-osgemm` | The real side on the OS-core and the imaginary side on the IS-core, in parallel | [6](06_einfft_mlp.md#65-dual-core-variant-einfft-tiled-is-osgemm) |
| `einfft-double-conflictfree` | Same, with each core in its own half of the banks and one GEMM launch per branch | [20](20_double_gemm_conflict_free.md#the-same-partition-applied-to-einfft-mlp) |

### VMamba SS2D

| App | What it does | Detail |
| --- | --- | :---: |
| `vmamba` | SS2D forward: P1 and P2 for each of the four scan directions, cross-merge, RMSNorm | [7](07_vmamba.md) |
| `vmamba-tiled` | Same, with P1 and P2 dInner-tiled | [7](07_vmamba.md#vmamba-tiled) |

### Microbenchmarks / diagnostics

| App | What it does |
| --- | --- |
| `nop` | 1024 `nop`s, as a boot and baseline test |
| `core-burner` | Runs a hardcoded mode that drives only the compute cores (activity probe) |
| `streamer-burner` | Runs a hardcoded mode that drives only the streamers (activity probe) |
