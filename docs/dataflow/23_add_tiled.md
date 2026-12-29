# 23. Add tiled (bidirectional-scan merge)

> [All dataflow pages](README.md)

App: [`add-tiled`](../../target/snitch_cluster/sw/apps/add-tiled/).

Element-wise FP8 add `out = a + b` of two tensors too large for TCDM. It merges the two scan
directions of a bidirectional Mamba block (VideoMamba: `out_proj(y_fwd + flip(y_bwd))`) between the
per-direction SUC runs and the shared output projection. As in the
[VMamba cross-merge](07_vmamba.md#vmamba), the flip is not part of the kernel: the add sees both
tensors in the same layout.

The add is element-wise, so the layout of `a` and `b` does not matter as long as they share it: both
are flat byte vectors of `nb_tiles` tiles of `numElem` elements (a multiple of 64 B).
Golden data comes from the SIMD generator (`DataGeneratorSIMD`, its FP8 add) for one tile; its
`numElem` and `n_acc` (unused here) are the app's data-shape params. Every tile streams that same
tile from L3, because the generator's run time grows quadratically with `numElem` (it indexes
linked lists for its complex and inner-product outputs); the TCDM pipeline and the DMA traffic are
those of `nb_tiles` distinct tiles.

## Tiling and double-buffering

Two `a` slots and two `b` slots, with the sum written in place into the `a` slot, as in
[RMSNorm tiled](14_rmsnorm_tiled.md#tiling-and-double-buffering).

Each tile is one `SIMD_ADD_FP8` launch: R7 streams `a`, R13 streams `b` and W3 writes the sum, one
32-lane beat per port per cycle. The `b` slots sit at a `+32 B` offset so R13 does not hit the bank
group R7 reads in the same cycle.

Per tile the DMA moves three tiles (two in, one out) against one SIMD pass over one tile, so the
kernel is DMA-bound.

## More than two inputs

`nb_in` (2 to 4, default 2) sums that many tensors in one program: `out = ((a + b) + c) + d`, the
SegFormer-head sum of the four upsampled stage outputs. Each further operand has its own slot pair and
adds one `SIMD_ADD_FP8` pass per tile that accumulates in place in the `a` slot, so the partial sums
never go to L3: per tile the DMA moves `nb_in` tiles in and one out. The generator has two operands
only; `c` and `d` are rotations of `b` and `a`, and the golden of the chained sum comes from
`fp8_ref.py`, an exact FP8 round-to-nearest-even add that reproduces the generator's two-input golden.
