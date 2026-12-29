# 5. FFT family

> [All dataflow pages](README.md)

> The maths of the partitioned DFT, the index conventions and the byte layouts:
> [memory_layouts/09](../../../chisel-ssm/docs/memory_layouts/09_fft.md).

Every FFT program runs a length-`L` complex DFT as a sequence of small IS-core
matmuls (the partitions). Between two partitions come a SIMD CMul with the twiddles
(the hadamard) and a re/im deinterleave (the reorder), after which the data is in the
byte order the next partition reads.

Where the deinterleave runs:

- **Un-tiled apps**: in a SIMD Noop launch of its own.
- **`fft-tiled` and `fft-3way-tiled`**: in the CMul itself. The `[2, 2]` spatial loop of
  the W3 writer (`ss = [8, re_region_size]`, temporal stride 16 B) scatters the re half of
  each 32 B output beat into one region and the im half into the other.

`L1`, `L2`, … are the factors of `L` on this page, never the TCDM.

**Verification.** Many FFT outputs are close to zero and lie on an FP8 rounding boundary,
so a few samples may differ from the reference by one LSB or round to zero.

## Un-tiled: `fft`, `fft-3way`, `fft-4way`

| App | Launches |
| --- | --- |
| `fft` (`L = L1·L2`) | partition 1 → hadamard → reorder → partition 2 |
| `fft-3way` (`L = L1·L2·L3`) | partition 1 → hadamard 1 → reorder 1 → partition 2 → hadamard 2 → reorder 2 → partition 3 |
| `fft-4way` (`L = L1·L2·L3·L4`) | the same pattern with four partitions, three hadamards and three reorders |

All buffers fit in TCDM at once and nothing is spilled to L3.

`fft-4way` validates the 4-way kernel and is not a performance target. Its reorder 2 is an
[`m3↔m4` transpose](../../../chisel-ssm/docs/memory_layouts/09_fft.md#992-reorder2-is-an-m3m4-transpose),
which the streamers cannot express, so the program does it in a scalar C loop. This is the
only byte reorder in software of all FFT apps.

## Techniques of the tiled apps

`fft-tiled` and `fft-3way-tiled` share four techniques.

**1. No psum zero-fill.** Every IS-core launch accumulates onto a psum read through R13, so
each accumulation needs a zero start. The launch that opens an accumulation reads its first
K-step from a resident zero buffer instead of a zero-filled psum:

- `fft-tiled` runs one K-step per launch. The zero source is one 64 B block, with R13's base
  on the block and its temporal stride 0.
- `fft-3way-tiled` runs at most two K-steps per launch. R13's base is the zero buffer and its
  K-stride is `psum − zero`, so K-step 1 reads the psum itself. Later launches of the same
  accumulation have K-stride 0.

**2. No output zero pad.** The core pads a requantised FP8 result
[to the size of the psum](../../../chisel-ssm/docs/memory_layouts/02_gemm_layouts.md#25-requant-and-transpose-of-the-is-core-output).
Every requantising launch bounds W3 to the real output beats, which skips the padding. The
padder then still holds `stale_beats = 5` zero beats in the W3 path (writer FIFO 4 + output
register 1). This count is a property of the RTL: the app hangs if it is too high and fails its
check if it is too low. The next launch is always a SIMD launch, started core before streamer
with zeroed shape CSRs. That resets the padder and sends the stale beats through the SIMD
output path, into bytes that are overwritten later or never read.

**3. Partition outputs in quarters.** The CMul reads the re and im half of a partition output
in the same beat. The halves are placed `L·D + 32` bytes apart (`L·D` elements in the tile), so
the four words of a beat lie in four different banks. Without the extra 32 B the distance is a
multiple of 256 B, and re and im hit the same bank in every beat.

**4. Launches back to back.** The streamer program of each launch is written during the
previous one ([8 §1](08_performance_optimization.md#1-csr-preloading-during-busy-wait)), and
the GEMM launches use [blocking starts](08_performance_optimization.md#3-start-and-wait-sequences).

## `fft-tiled` (2-way)

The two phases have different constraints and are tiled along different axes:

- **Phase A** (partition 1 and the CMul) is dModel-tiled. Each tile loads a `dModel` slice of
  the input and runs the two launches.
- **Phase B** (partition 2) accumulates the full `partition2_out` psum in TCDM, one K-step per
  launch (`NO_REQUANT`, requant on the last). It reads its K-steps from a K-tile slot of
  `K_2_t = K_2/nb_tiles_B` K-steps.

With `K_1 > 1` the psum of partition 1 sits in front of the quarters.

**Where the stale beats go.** A W3-only SIMD launch (R7 and R13 bounds 0, W3 bound `stale_beats`)
drains them: in Phase A into cells the CMul overwrites next, after Phase B into the dead K-tile
slot.

**Where `hadamard_reordered` lives** (chosen by `plan()` in `memory_model.py`):

- **direct** (`nb_tiles_B == 2`, so K-tile 0 is exactly the re half): the CMul writes each
  tile's re half in place into the K-tile slot (W3 k2-group stride = one full K-step, base =
  the tile's `d0` offset) and its im half into a separate im region (W3 re/im split stride =
  `im − slot`). The re half never leaves TCDM.
  - **resident** (both halves and the psum fit): the im region sits clear of the psum, and
    Phase B reads it in place. Nothing goes through L3.
  - otherwise the im region lies under the future psum. Each tile's im half is spilled to L3
    behind the next tile's compute and reloaded into the K-tile slot for Phase B.
- **fallback** (any other `nb_tiles_B`, direct does not fit, or `direct: 0` in the params): the
  CMul writes per-tile ping-pong slots that are spilled to L3, one DMA per k2-group and re/im
  half. K-tile 0 loads behind the last spill when its slot stays below them.

In the non-resident modes the K-tile slot is a ring: K-step `k` sits in cell `k % K_2_t` and is
loaded from L3 as soon as launch `k − K_2_t` has consumed the cell, so with `K_2_t > 1` the
reloads hide behind the running launches.

**Tile order.** Partition 2 reads `hadamard_reordered`
[K-tile-major](../../../chisel-ssm/docs/memory_layouts/09_fft.md#95-inter-step-reordering). The
CMul emits one `seqLenUnroll`-element block per beat, one k2-group of a fixed `(l1, d)`. The four
temporal levels `[k2-group, l1, M-tile, d]` of its W3 write place each block at the tile-local
position `(k2g·dModel_tile + d)·L1 + m`. A tile's k2-group is then one contiguous run of
`dModel_tile·L1` blocks, which lands in L3 at `(k2g·dModel + d0)·L1`. Phase B reads each K-step as
one contiguous L3 chunk.

| Tensor                  | Phase | Lifecycle                                                         |
| ----------------------- | ----- | ----------------------------------------------------------------- |
| `weight1`, `weight2`    | A / B | shared, preloaded once                                            |
| `twiddles`              | A     | shared, the same for every `d`                                    |
| `in_tile`               | A     | per-tile dModel slice, ping-pong against the DMA                  |
| `partition1 slot`       | A     | `[psum (K_1 > 1) \| re quarter \| im quarter]`, single            |
| `had_reord_a_tile`      | A     | fallback only: per-tile CMul output, ping-pong                    |
| `zero`                  | A / B | shared 64 B block                                                 |
| `hadamard_reordered_l3` | A→B   | L3 spill: im half (direct) or all of it (fallback), unused when resident |
| `had_reord_b_ktile`     | A / B | K-tile slot; direct: the re half, written by the CMul             |
| `im region`             | A / B | direct: im half, under the psum unless resident                   |
| `partition2_out`        | B     | full accumulator and final FFT output                             |

`partition2_out` is sample-checked in TCDM. The L3 copy of `hadamard_reordered` is checked in the
fallback mode only, because in direct mode its re half never reaches L3.

## `fft-3way-tiled`

`dModel` is a batch axis of every partition: the weights and twiddles are the same for all `d`. The
whole 3-way kernel is therefore run once per slice of `dM = dModel/nb_tiles_A` channels. Every
intermediate buffer shrinks to `1/nb_tiles_A`, and nothing but the input, the twiddles and the
output goes through L3. Tiling each phase along its own axis, as in `fft-tiled`, would keep the
full BF16 outputs of partitions 2 and 3 resident.

Per slice:

1. Gather the input and twiddles of an l3-tile into contiguous buffers. The l3-tiles run in
   descending order; with `nb_l3 = 1` there is one, the whole slice.
2. Run partition 1 → hadamard 1 → partition 2 → hadamard 2 on it. Hadamard 2 writes the tile's
   `[re|im]` K-blocks straight into the full `H2` (its W3 split stride is the im-region offset, its
   base the tile's K-block).
3. After the last l3-tile, run partition 3 as an accumulation over `H2`, K-tiled over `nb_l3`.
4. Scatter `partition3_out` into its d-slice of the output in L3. The output is `K_M_N`-flattened
   with `d` outer in the column axis, so the slice is `M_3 = 2·L3/seqLenUnroll` strided row blocks and
   takes one 2-D DMA (`repeat = M_3`, strides `out_block_full` and `out_block_slice`). The block sizes
   count the real FP8 bytes (`{dModel,dM}·L1·L2·seqLenUnroll`), not the padded length.

**K-chunks.** Partition 2 and the partition 3 chunks have two K-steps by construction. Partition 1
(`K_1 = L1/16`) is cut into `nb_k1 = ⌈K_1/2⌉` launches, with requant and transpose on the last.

**Psum and output of partitions 1 and 2 (`P+F`).** W3 writes the FP8 output behind the psum, so the
buffer is `[psum K-step 0 (2-K-step launches only) | FP8 output]`, six quarters of
`q_stride = Lt·dM + 32` bytes: four for a BF16 K-step and two for the FP8 output.

**Where the stale beats go.**

- The CMuls take them as a 5-beat prefix of their W3 program (base −5 beats, bound +5). The re
  prefix lands below the target, in pad bytes or in the next-lower l3-tile's block, which is written
  later. The im prefix lands in the tail of the re half before that is written (hadamard 1) or in the
  `h_gap` between `H2`'s re and im regions (hadamard 2). Partition 3 skips the gap through its R12
  K-stride (`nb_l3 = 1`) or its im-chunk base.
- After partition 3, a W3-only SIMD launch as in `fft-tiled` drains them into pad bytes.

**TCDM layout** (`plan()` in `memory_model.py`, offsets exported to `data.h`):
`[weights | pad | H2_full (re, gap, im) | zero | pad | in | tw1 | tw2 | P+F | pad | H2c]`.

- With `nb_l3 = 1` nothing is prefetched into `in` before partition 2 ends, so `H2c` overlays it.
- **Hidden** layout: partition 3's psum `P3` overlays the dead `P+F`/`H2c` scratch but stays above
  `in`/`tw1`/`tw2`. Its FP8 output sits behind it, clear of everything the next slice's partition 1 and
  hadamard 1 write.
- **Compact** layout, when the hidden one does not fit: `P3` overlays all the scratch from `in` on. Its
  last launch keeps the zero pad and writes the output in place (no stale beats), and the scatter and
  the next slice's gathers run serially after it.
- The zero buffer is `P3`-sized when that fits. Otherwise it is `P`-sized, and `P3` is zero-filled by
  DMA once per slice.

| Tensor | Lifetime | Notes |
| --- | --- | --- |
| `weight1/2/3` | all slices | preloaded once |
| `zero` | all slices | first psum K-step of every accumulation |
| `in_tile`, `tw1_tile`, `tw2_tile` | per l3-tile | gathered from `dft_in` and `twiddles` |
| `P+F` | per l3-tile | psum and output of partitions 1 and 2 |
| `H2c` | per l3-tile | hadamard 1 output, FP8 `2·Lt·dM` |
| `H2_full` | until partition 3 ends | partition 3 input `[re\|gap\|im]`, FP8 `2·L·dM` |
| `P3` | partition 3 → scatter | BF16 psum `2·L·dM·2`, with the FP8 output behind it |
| `output` | L3 | assembled by the per-slice scatter |

**DMA behind compute.** The `tw2` gather of a tile rides behind partition 1 and hadamard 1, the next
tile's `in`/`tw1` gathers behind partition 2 and hadamard 2, the next slice's first gathers behind
partition 3, and a slice's scatter behind the next slice's partition 1 and hadamard 1. In the hidden
layout only the first gathers and the last scatter are serial.

**Choosing `nb_tiles_A`.** Consecutive launches depend on each other's data and share the R13/W3 ports,
so they cannot overlap, and each one pays the pipeline fill and drain. Fewer launches are better: take
the largest `dM` that fits the TCDM. The result does not depend on `nb_tiles_A`, because every
quantisation is per element.

Only the final `partition3_out` is checked, in L3.

## `fft-3way-L8` (`L3 < seqLenUnroll`)

`fft-3way-tiled` needs every factor to be a multiple of `seqLenUnroll = 16`. `fft-3way-L8` allows an
`L3` below 16 (e.g. `2048 = 16·16·8`) by padding `m3`. Stages 1 and 2 run at `L3t = 16`, with the real
`L3` values of `m3` gathered into zeroed buffers. The pad stays zero through these linear stages, and
the real results land at `m3 = 0..L3-1`. The real input of partition 3 is then extracted, and partition
3 runs at the real `L3`. `nb_l3 = 1` in this mode.

Two points are specific to `L3 < 16` and change nothing for a larger `L3`:

1. **Padding of `twiddles2`.** `simdInterleaveRealImag` groups 16 lanes, and with only `L3` values of
   `m3` per `k2` it would pack several `k2` into one group. The generator therefore pads the `m3` of each
   `k2` row to 16 with zeros before it interleaves. `twiddles1` mixes `m3` with `m2` and needs no padding.
2. **Extraction of the partition 3 input.** At `L3t = 16` reorder 2 emits `[re region | im region]`, each
   with one block of 16 `m3` per column. The real input (`K = 1`) is `[N][L3 re, L3 im]`. The extraction
   copies the first `L3` values from each region (the im region is at `+Lt·dM`) into each packed group.

Only `L3` can be small: `L1` must be a multiple of `seqLenUnroll`, and with `L2 < 16` the program hangs,
because the reorder in front of partition 2 needs blocks of 16 `m2`.
