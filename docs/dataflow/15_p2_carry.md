# 15. p2-carry: sequence-tiled Phase 2 with state carry

> [All dataflow pages](README.md)

`p2-carry` runs the whole Mamba [Phase 2](04_mamba_main.md) for a long `seqLen`, output projection
included, as one program:

- **Phase A** is Phase 2 without the isCore, in L-tiles that hand the SSM hidden state to each other as in
  [suc-carry](13_suc_carry.md). It needs no async rings.
- **Phase B** is the output projection. The state carry and the isCore both need the R13/W3 ports, so the
  projection cannot share a launch with the SUC. It runs after all L-tiles and reads `y` back from L3.

## Phase A: osCore one tile ahead

Launch `l` runs the
osCore on L-tile `l` and the switchCore + SUC on L-tile `l-1`, so every input a core streams is complete
when the launch starts and the R10 gate reader is released at START (no safe-to-start gauge):

- osCore projects `oscore_in[l] → z[l]` (W0) into the free z slot; the SUC reads `z[l-1]` (R10) from the
  other slot.
- switchCore + SUC produce `y[l-1]` (W2); the hidden state loads from R13 and saves to W3.
- `nb_l_tiles + 1` launches: launch 0 is `OSGEMM` (osCore only), launches `1 … nb_l_tiles-1` are
  `PHASE2_NO_ISCORE`, the last is `SUC_ONLY`. The state load and save bits are OR-ed on for the SUC tile. An
  idle core's ports are switched off by a zero temporal bound.
- Per launch only `MODE`, the slot base pointers and the port enables change. All but `MODE` are
  [preloaded](08_performance_optimization.md#1-csr-preloading-during-busy-wait) during the previous launch.
- The DM core gathers the operands of the next launch (`oscore_in` for its osCore tile, `dt`/`BC`/`x` for
  its SUC tile) and spills finished `z`/`y` tiles (convFormat) to L3 while the accelerator computes.

The state serialises the L-tiles, so Phase A runs at the SUC rate with the osCore hidden underneath.

### Channel slices (`nb_tiles`)

The SUC treats the `dInner` channels independently, so Phase A can run them
`dInner/nb_tiles` at a time, each slice over all its L-tiles before the next one starts. A narrower slice
leaves room for a longer L-tile, which spreads the fixed cost of a launch over more tokens, and it shrinks
the resident osCore weight to `dModel·dInner/nb_tiles`.

- The tiles of all slices form one sequence: the osCore starts on slice `c+1` while the SUC finishes slice
  `c`. There is one fill and one drain launch in total, `nb_tiles·nb_l_tiles + 1` launches.
- The state is not loaded on a slice's first L-tile and not saved on its last, so one state buffer serves
  all slices.
- The weights, `A` and `D` of a slice replace those of the previous slice between two launches: the osCore's
  before the launch of its first tile, the switchCore's and SUC's one launch later.
- `oscore_in`, `dt` and `BC` are shared by all channels, so every slice reads them from L3 again.

Phase B is not sliced: its `K`-tiles cover the full `dInner`.

### Bank split (`bank_split`)

The SUC reads `BC` (R7) in every cycle, so each bank conflict on `BC` costs a SUC
cycle. The bank split gives Phase A's buffers fixed columns of the TCDM rows, a column being the 64 B of 8
neighbouring banks (one superbank), so that most other ports never reach the banks of `BC`:

| `bank_split` | banks 0-7 | banks 8-15 | banks 16-23 | banks 24-31 |
| --- | --- | --- | --- | --- |
| `0` | all buffers contiguous | | | |
| `1` | `oscore_in`, `oscore_weight`, `dt` | `oscore_in`, `oscore_weight`, `dt` | `BC`, state, `A` | `BC`, state, `A` |
| `2` | `oscore_in`, `dt` | `oscore_weight`, `dt` | `BC`, state, `A`, `z` | `BC`, state, `A` |

- The osCore needs `dModel/384` of the SUC's time. Below 1, split `1` is enough. At 1 the osCore's own conflicts
  count too, and split `2` also separates its input from its weight.
- `x`, `y` and the small buffers stay contiguous. A DMA beat takes all 8 banks of a superbank for a cycle, and
  contiguous transfers spread these beats over the four superbanks.
- `BC` is read through the half-preserving swizzle ([22](22_agu_xor_swizzle.md), remap `2`), and datagen
  pre-swizzles its image for it.
- A buffer in `n` columns takes `4/n` times its size in rows, and buffers in different columns share these rows.
  The DMA loads it with a 2-D transfer.
- The osCore weight of one `K`-step (`dModel·dInnerUnroll` bytes) has to fill whole rows of its columns: 128 B in
  split `1`, 64 B in split `2`. A `z` in one column cannot be spilled, so split `2` needs `out_proj: 0`.

### Phase A only (`out_proj: 0`)

The program stops after Phase A and `y` is its output: the input
projection and the SUC of a block in one program, with `z` never leaving TCDM. The output projection then
runs as its own GEMM program.

## Phase B: output projection

`out = y · iscore_weight + bias` reduces over `dInner`, tiled along `K` as in
[isgemm-tiled](02_iscore_kernels.md#isgemm-tiled) but without double-buffering. `dInner` is the outermost
axis of convFormat, so a `K`-tile of `y` or of the weight is one contiguous transfer. The isCore input
reader R11 is released at start, because `y` is complete. `nb_op_k_tiles` (default 4) sets the number of
`K`-tiles.

## Footprint

Neither phase holds a buffer it does not need, so each has its own bound:

- **Phase A** does not grow with `seqLen`: it holds two slots of every L-tile buffer plus the state, weights,
  `A` and `D` of one channel slice. Its bound is the osCore weight (`dModel·dInner/nb_tiles`), which `nb_tiles`
  slices: `dModel=384`, `dInner=768` runs as 4 slices of 192 channels with `L_tile=128`. A Phase A above the
  TCDM budget fails at build time.
- **Phase B** holds the full `out` psum (`seqLen·dModel`, BF16) plus one `K`-tile of `y` and of the weight. The
  program aborts if that does not fit; `out_proj: 0` avoids it.
