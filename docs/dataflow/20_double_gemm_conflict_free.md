# 20. Double GEMM, bank-conflict-free

> [All dataflow pages](README.md)

`double-gemm-conflict-free` runs the same two independent GEMMs as
[`is-osgemm-tiled`](02_iscore_kernels.md#is-osgemm-and-is-osgemm-tiled). A bank-partitioned memory
layout keeps the two cores from ever contending for the same bank.

## Disjoint bank halves (skip-128 layout)

Because the two GEMMs share no data, each can own half the banks. OSGEMM buffers are placed in
banks 0–15 and ISGEMM buffers in banks 16–31. Then no osCore streamer can ever address a bank an isCore streamer uses, so all
cross-core conflicts vanish; only each GEMM's own three/four streamers contend, within its own 16
banks.

Confining a buffer to one bank half requires a sparse **skip-128** layout, because a contiguous
buffer sweeps all 32 banks. Each 128 B logical block (the low half of a 256 B region = banks 0–15,
or the high half = banks 16–31) is placed on a 256 B centre; the opposite half of every region
belongs to the other GEMM. So a logical offset `L` maps to physical
`2·(L & ~127) + (L & 127)` within an arena whose base fixes `addr[7]` (0 for OSGEMM, +128 for
ISGEMM).

### Overlapping the two heaps

Each buffer still costs 2× its logical size, but the wasted half is exactly the half the *other*
GEMM owns. So the two heaps share the **same** base (ISGEMM at base + 128), overlapping the same
address region: OSGEMM fills the low halves, ISGEMM the high halves of the same 256 B blocks. They
can never share a bank, yet no half is wasted. The resident set is therefore `2·max(OS, IS)`, not
`2·OS + 2·IS` — when the two GEMMs are balanced this equals the footprint without a partition.

### Streamer addressing

The skip-128 map is realised purely in the streamer AGUs: the innermost loop
dimension is split so it sweeps exactly one 128 B block, then the block stride and every original
outer stride are doubled. For the AGU's linear addressing to reproduce the
skip-128 layout, two constraints must hold, which the datagen asserts:

- each streamer's contiguous beat run must split cleanly into 128 B blocks (`dim0_bound` divisible
  by `128 / beat_stride`);
- every outer stride must already be a multiple of 128. With `dInnerUnroll = 24` and the 256-bit
  weight width, this reduces to **`dModel` being a multiple of 16** (and the usual seqLen/dInner
  unroll-divisibility), plus every DMA'd buffer length being a multiple of 128 B.

### DMA

The DM core scatters contiguous L3 inputs into the skip-128 TCDM buffers and gathers the skip-128
outputs back to contiguous L3 with one 2-D transfer each (128 B blocks, 256 B / 128 B strides).
The osCore output `D_os` is spilled per tile, the isCore accumulator `CD_is` with the last tile.

## Full-layer program (`nb_chunks`)

With `nb_chunks > 1` the app runs that many activation chunks back to back in one tile pipeline
(each chunk replays the golden chunk). `A_os` and the `CD` accumulator ping-pong per chunk: the DM
core scatters the next chunk's `A_os` and bias with its first tile and gathers `CD` with the spill of
the chunk's last tile, so no chunk boundary stops the accelerator. The timed region covers all DMA,
including the `A_os`/bias load and the `CD` gather.

## The same partition applied to EinFFT MLP

`einfft-double-conflictfree` applies the same skip-128 layout to the dual-core EinFFT MLP of
[`einfft-tiled-is-osgemm`](06_einfft_mlp.md#65-dual-core-variant-einfft-tiled-is-osgemm).

The SIMD fuse after the GEMM runs alone, so its scratch, bias and output buffers stay contiguous. It
does read the skip-128 `rr`, `ii` and psum the GEMM left behind, so the readers of those buffers walk
skip-128 too (`R7_widen` and `R7_bf16_skip`). The map is a pure function of the logical offset, so a
reader may use another beat stride than the writer did.

### One GEMM launch per branch

`einfft-double-conflictfree` runs the four matmuls of a (layer, branch) in a single `IS_OSGEMM_NO_REQUANT` launch,
with the golden data of `einfft-tiled-is-osgemm`.

- **OS core** computes `[rr | ii]` as one GEMM with `N = 2·dPerB`. `R0` sweeps the whole activation
  (`K·M` beats) per N-tile and uses its outermost loop to step from `x_re` to `x_im`; `R1` walks
  `[W_re | W_im]` and `W0` writes `[rr | ii]` linearly. The three pairs are adjacent in the OS half.
- **IS core** reduces over `K = 2·dPerB`: `R11` reads `[x_re_cv | x_im_cv]`, `R12` reads
  `[W_im_is | W_re_is]`, and the psum seeded with `b_im` ends as `b_im + ri + ir`.
- CSRs: `D_MODEL = D_FINAL = dPerB` (OS K, IS N and the SIMD `n_acc`), `D_INNER = 2·dPerB`.

Since the OS core sees `2·dPerB/24 ≥ 2` N-tiles, `dModel = 96` (`dPerB = 24`) runs here. A weight
tile of `24·dPerB` B is then no multiple of 128 B, so weights use 64 B pieces on the same 256 B
centres (`w_block` in `data.h`; the DMA scatter and the `R1`/`R12` programs follow it).

SimbaCore latches its mode at its own START while `R7`/`R13`/`W3` are routed by the latched mode, so
on a mode change SimbaCore is started before the streamers (`gemm_start`, `simd_pulse`).

### Launch chaining

Each (layer, branch) is four launches: the GEMM, the two real-side SIMD passes and the imag narrow.
Every streamer program is [preloaded](08_performance_optimization.md#1-csr-preloading-during-busy-wait)
during the previous launch, the next branch's GEMM program during the imag narrow. Only the mode and
shape CSRs and the START pulses sit between launches.

Both GEMM cores move one `16×24` block per 48 cycles at best (64-bit serial ports), so at
`dPerB = 24` the launch is port-bound and takes twice the MAC-bound time.
