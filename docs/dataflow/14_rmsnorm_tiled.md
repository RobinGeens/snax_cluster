# 14. RMSNorm tiled (with residual)

> [All dataflow pages](README.md)

`rmsnorm-tiled` computes `out = rmsnorm(x) * weight + y` for arbitrarily large seqLen by tiling the
sequence axis. RMSNorm is per-token and the residual add is elementwise, so every L-tile is fully
independent.

## Tiling and double-buffering

The activation `x` and residual `y` (both seqLen × dModel, BF16) are split into `nb_tiles`
L-tiles (`L_tile` a multiple of `simdLanes_bf16 = 16`). Both are laid out group-major
`[group][D][lane]` (seqLen unrolled over 16 lanes), so an L-tile is a contiguous byte range.

The tiles go through the [three-stage pipeline](08_performance_optimization.md#41-three-stage-pipelined-loop)
with two x slots and two y slots. The result is written in place into the x slot, so the slot that is
not being computed on first gives its result to L3 and then takes the next tile. The per-token `rms`
scratch is a single compute-local buffer.

## Four SIMD passes per tile

Every launch has a fixed start and drain cost, so the five launches of the
[RMSNorm chain](03_simd_kernels.md#rmsnorm) are folded into four, residual included:

| # | mode      | size | operation |
|---|-----------|------|-----------|
| 1 | Rms       | LtD (big)  | `rms ← Σ x²` |
| 2 | Rsqrt     | Lt (small) | `rms ← 1 / √(Σ x²)` |
| 3 | Mul       | LtD (big)  | `x ← x · rms` (broadcast over D) |
| 4 | FmaStream | LtD (big)  | `x ← x · weight' + y` (`weight'` held per channel, y streamed) |

- The `× 1/D` pass is folded into the weight: the generator emits `weight' = weight · √D` (BF16), because
  `x / √(Σ x²) · weight · √D = x / √(mean x²) · weight`.
- Rsqrt runs only on the per-token `rms` vector. Its unit is iterative and stalls the streamer, so the
  passes over the full tile use `Rms`, `Mul` and `Fma` only.
- The FmaStream b/c stream is one affine column walk: the weight row is prepended to each
  y slot (row 0, DMA'd once at startup), so per channel R13 reads `[weight'[ch], y column]`
  with bounds `[1 + Lt/lanes, D]`. `n_acc = Lt/lanes` sets the group length.
- The y slots sit at a `+32 B` offset so their column walk's bank group does not contend
  with the x slots' R7/W3 column walks during the fused pass.
