# 6. EinFFT MLP: `einfft`, `einfft-tiled`, `einfft-tiled-is-osgemm`

> [All dataflow pages](README.md)

> Byte layouts of every buffer: memory_layouts/07,
> [§7.3](../../../chisel-ssm/docs/memory_layouts/07_mode_reference.md#73-einfft-mlp-on-the-os-core-osgemm) for the
> OS-core and
> [§7.4](../../../chisel-ssm/docs/memory_layouts/07_mode_reference.md#74-einfft-mlp-on-both-cores-is_osgemm) for both cores.
> Reference: `chisel-ssm/src/test/scala/simbalib/EinfftMlpLib.scala`.

The EinFFT MLP is the 2-layer complex MLP behind the EinFFT projection:

```
Layer 1 (with ReLU)
  x_re_1 = ReLU(  x_re · W1_re  −  x_im · W1_im  +  b1_re )
  x_im_1 = ReLU(  x_re · W1_im  +  x_im · W1_re  +  b1_im )

Layer 2 (no activation)
  x_re_2 =       x_re_1 · W2_re  −  x_im_1 · W2_im  +  b2_re
  x_im_2 =       x_re_1 · W2_im  +  x_im_1 · W2_re  +  b2_im
```

All tensors have a leading axis of 4 independent **branches**. A product is therefore 4 matmuls of
`(L, dPerB) @ (dPerB, dPerB)` with `dPerB = dModel/4`, and the programs loop over layers and branches.
One branch of one layer takes four matmuls and one fuse per complex side:

```
rr = x_re · W_re     ii = x_im · W_im          out_re = ReLU?( rr − ii + b_re )
ri = x_re · W_im     ir = x_im · W_re          out_im = ReLU?( ri + ir + b_im )
```

The matmuls run on the GEMM cores and the fuse on the SIMD core.

## 6.1 ConvFormat throughout

The OS-core writes its output in ConvFormat. The SIMD streamers walk that buffer linearly, so every
later buffer keeps the same byte order and no core reorders data. Three things in the generated data
make this work:

- The reference outputs are in ConvFormat per branch, so the results are checked in place.
- `datagen.py` expands the bias over `L` in the same order, so R13 reads it linearly.
- Layer 2 does not read the output of layer 1, because an OS-core input has another layout. The
  generator emits the quantised output of layer 1 a second time as an OS-core input (`x_2_*`), and
  the program loads that from L3.

## 6.2 The SIMD fuse

The fuse of one side takes two launches:

| Launch | Mode | R7 | R13 | W3 |
| --- | --- | --- | --- | --- |
| 1 | `SIMD_SUB_FP8_REQUANT` (real), `SIMD_ADD_FP8_REQUANT` (imag) | `rr` / `ri` | `ii` / `ir` | `bf16_a` |
| 2 | `SIMD_ADD_BF16_RELU_REQUANT` (layer 1), `SIMD_ADD_BF16_REQUANT` (layer 2) | `bf16_a` | bias | output (FP8) |

Launch 1 computes in FP8: the result is rounded to FP8 and then widened to BF16. The generator rounds
at the same point. An FP8 and a BF16 beat hold different numbers of elements, so the two launches
have different bounds and each one writes the full streamer program.

**At least two output tiles.** An OSGEMM launch in front of a SIMD launch must compute
`N = dInner/24 ≥ 2` output tiles.

## 6.3 `einfft`

Un-tiled. The inputs of both layers, the expanded biases and the outputs stay in TCDM for all 4
branches. Per layer and branch the program loads `W_re` and `W_im`, runs the four OSGEMMs (`rr`,
`ir`, `ii`, `ri`), which only change the base pointers of R0, R1 and W0, and fuses the two sides.

## 6.4 `einfft-tiled`

Tiled along the output channels `N`. This is the activation-stationary order of
[`osgemm-tiled`](01_oscore_kernels.md#osgemm-tiled): the activations of a branch stay resident and
the weights are streamed in tiles.

**Two launches instead of four.** The matmuls of a tile are paired by the activation they share:

```
out_A = x_re · [W_re | W_im] = [rr | ri]
out_B = x_im · [W_re | W_im] = [ir | ii]
```

A launch computes the output tiles of two matmuls, so it has the two that §6.2 asks for even when a
weight tile is a single one. The only constraint is that `nb_tiles` divides `dPerB/24`. Weights and
outputs both have `N` as their outermost axis, so the tile of `W_im` sits right behind that of `W_re`,
and each half of `out_A` and `out_B` is a complete ConvFormat matrix for the fuse.

**Fuse per tile.** The fuse of a tile runs right after its two OSGEMMs, so the matmul outputs, the
BF16 staging buffer and the outputs hold one tile. The floor of the footprint is the activations and
the bias of a branch.

| Buffer | Lifecycle |
| --- | --- |
| `x_re`, `x_im` | one branch, loaded from L3 at its first tile |
| expanded bias (re, im) | one branch, ping-pong |
| `[W_re \| W_im]` | one tile, ping-pong |
| `out_A`, `out_B`, `bf16_a` | one tile, overwritten by the next |
| output (re, im) | one tile, ping-pong, spilled to L3 |

The tiles of a branch go through the
[three-stage pipeline](08_performance_optimization.md#41-three-stage-pipelined-loop).

**Bias expansion.** Expanded over `L`, the bias of an output tile is the same row `L/16` times. L3
holds that row once, and a 2-D DMA within TCDM with source stride 0 repeats it.

## 6.5 Dual-core variant: `einfft-tiled-is-osgemm`

The four matmuls are split by complex side over the two GEMM cores and run in two
[`IS_OSGEMM`](02_iscore_kernels.md#is-osgemm-and-is-osgemm-tiled) launches without requant:

| Launch | OS-core (real side) | IS-core (imaginary side) |
| --- | --- | --- |
| A | `rr = x_re · W_re` | `psum = b_im + x_re · W_im` |
| B | `ii = x_im · W_im` | `psum = psum + x_im · W_re` |

- **Real side:** the fuse of §6.2.
- **Imaginary side:** the IS-core adds the bias and both products on its psum, as in a reduction with
  two K-tiles. One SIMD launch remains, which applies the ReLU (layer 1) and narrows to FP8. The
  products are never rounded to FP8, and the generator accumulates in the same order.

Each core reads its own copy of the activations and weights, in its own layout.

**Constraints.**

- The program is not tiled, so all buffers of a branch are resident. `dInner` is the output axis of
  the OS-core and the reduction axis of the IS-core, so an N-tile of one side would be a K-tile of
  the other.
- `dModel ≥ 192`, for the two output tiles of §6.2. The two matmuls of a core do not share an
  activation, so they cannot be paired as in §6.4.
- `seqLen ≥ 32`. With a single block of 16 tokens, the narrowing launch reads the psum in the wrong
  order.

`einfft-double-conflictfree` runs the same split without bank conflicts and in one GEMM launch per
branch, see [20](20_double_gemm_conflict_free.md#the-same-partition-applied-to-einfft-mlp).
