# 5. FFT family: `fft`, `fft-tiled`, `fft-3way`, `fft-3way-tiled`, `fft-4way`

> **All pages:**
> [README](README.md) ·
> [1. OS-core kernels](01_oscore_kernels.md) ·
> [2. IS-core kernels](02_iscore_kernels.md) ·
> [3. SIMD / RMSNorm kernels](03_simd_kernels.md) ·
> [4. Mamba main](04_mamba_main.md) ·
> **5. FFT family (this page)** ·
> [6. EinFFT MLP](06_einfft_mlp.md) ·
> [7. VMamba SS2D](07_vmamba.md) ·
> [8. Performance optimization](08_performance_optimization.md) ·
> [9. Async tiling](09_async_tiling.md) ·
> [12. SUC async](12_suc_async.md) ·
> [14. RMSNorm tiled](14_rmsnorm_tiled.md) ·
> [20. Bank-conflict-free double GEMM](20_double_gemm_conflict_free.md) ·
> [21. Conv downsample (im2col GEMM)](21_conv_downsample.md)

> Byte layouts (weights, twiddles, intermediates, the `flattenB`
> reorder output): [memory_layouts/09](../../../chisel-ssm/docs/memory_layouts/09_fft.md).

All FFT programs implement an **EinFFT-style partitioned DFT**: a length-`L`
complex DFT is run as a sequence of small IS-core matmuls interleaved with
SIMD Hadamards (CMul) and re/im deinterleaves. The
streamer chain is fully on-chip — there are no software byte reorders
between stages (the one exception is `fft-4way`'s reorder2 `m3↔m4`
transpose, a scalar C loop in the un-tiled validation harness — see that
section). In `fft-tiled` and `fft-3way-tiled` the
deinterleave is fused into the CMul itself: the W3 writer's `[2, 2]` spatial loop (`ss = [8, re_region_size]`, 
temporal stride 16 B) scatters each 32 B CMul output beat's re half into the first output region and its im half into the second, 
so no separate SIMD-Noop pass exists there. The un-tiled apps (`fft`, `fft-3way`, `fft-4way`) still run
the deinterleave as a dedicated SIMD Noop pass.

**The no-software-reorder trick.** The data generator emits inputs in a
byte layout chosen so each SIMD-Noop deinterleave output is *already* in
the format the next IS-core partition consumes. This is why no stage needs
a software byte loop between accelerator launches (again excepting
`fft-4way`'s reorder2 transpose).

## `fft` (2-way, `L = L1 · L2`)

Four accelerator stages in order:

1. **partition 1** — IS-core matmul against `weight1`.
2. **hadamard** — SIMD CMul against the twiddle table.
3. **reorder** — SIMD Noop that deinterleaves re/im into a partition-2-ready
   layout.
4. **partition 2** — IS-core matmul against `weight2`. Produces the FFT
   output.

The first IS-core launch uses an output bank-transposed mode (its FP8 result
goes through the bank transposer so the downstream SIMD CMul can read it via
the banked port); the final IS-core launch uses the plain mode.

| Tensor                 | Role                                  |
| ---------------------- | ------------------------------------- |
| `weight1`, `weight2`   | partition GeMM weights (in)           |
| `in`                   | DFT input (in)                        |
| `twiddles`             | hadamard twiddles (in)                |
| `partition1_out`       | stage-1 output (intermediate)         |
| `hadamard_out`         | stage-2 output (intermediate)         |
| `hadamard_reordered`   | stage-2B reorder output (intermediate)|
| `partition2_out`       | FFT output                            |

## `fft-tiled` (2-way, tiled)

(Naming: `L1`/`L2` are the FFT butterfly dimensions, `L = L1·L2` — not the TCDM
scratchpad, which is also colloquially called "L1".)

Tiles use different axes per phase, because the two phases have different
constraints:

- **Phase A** (partition 1 + hadamard with fused re/im deinterleave) is
  dModel-tiled. Each tile DMAs a `dModel`-slice of the input in and runs the two
  accelerator stages. The fused CMul write emits the tile in `flattenB`
  (K-tile-major) order — the layout the Phase B IS-core reads (see below).
- **Phase B** (partition 2) accumulates the FULL `partition2_out` psum in TCDM,
  one K-step per launch (`NO_REQUANT`, requant on the last), reading its K-steps
  from a K-tile slot of `K_2_t = K_2/nb_tiles_B` K-steps.

**Where `hadamard_reordered` lives** (chosen by `memory_model.py` `plan()`):

- **direct** (`nb_tiles_B == 2`, so K-tile 0 is exactly the re half): the CMul
  writes each tile's re half **in place** into the K-tile slot (W3 k2-group stride
  = one full K-step, base = the tile's `d0` offset) and its im half into a separate
  im region (W3 re/im split stride = `im − slot`). The re half never leaves TCDM.
  - **resident** (both halves and the psum fit): the im region sits clear of the
    psum, Phase B reads it in place and nothing goes through L3.
  - otherwise the im region lies under the future psum: each tile's im half is
    spilled to L3 behind the next tile's compute and reloaded into the K-tile slot
    for Phase B.
- **fallback** (any other `nb_tiles_B`, direct does not fit, or `direct: 0` in the
  params): the CMul writes
  per-tile ping-pong slots that are spilled to L3 (one DMA per k2-group and re/im
  half); K-tile 0 loads behind the last spill when its slot stays below them.

In the non-resident modes the K-tile slot is a ring: K-step `k` sits in cell
`k % K_2_t` and is loaded from L3 as soon as launch `k − K_2_t` has consumed the
cell, so with `K_2_t > 1` the reloads hide behind the running launches.

**Launches.** Every IS-core launch runs a single K-step:

- The launch that opens an accumulation reads its psum from a 64 B zero block
  (R13 base = the block, temporal stride 0), so no psum is ever zero-filled.
- The requantising launch stops W3 after its last real beat. The core pads an FP8
  result with as many zero beats as real ones (BF16 footprint); bounding W3 to the
  real beats skips that half. The padder then holds 5 zero beats in the W3 path
  (writer FIFO 4 + output register 1). A following SIMD start with zeroed shape
  CSRs, **core before streamer**, resets the padder and a W3-only program (R7/R13
  bounds 0, W3 bound 5) drains them into cells that are overwritten next (the CMul
  target in Phase A, the dead K-tile slot after Phase B). The count is a property
  of the RTL: the app hangs if it is too high and fails its check if too low.
- Partition 1's FP8 output is written as a re and an im quarter `L·dModel_tile + 32`
  bytes apart (W3 `[q, 2]`), which puts the four words of a CMul input beat (R7
  spatial `[64, quarter]`) in four different banks. With `K_1 > 1` the psum sits in
  front of the quarters.
- A start CSR fires on the write and the write blocks until the unit is idle, so a
  GEMM launch is `streamer start, core start, delayed-R11 start` with only a
  core-busy poll before the next one. Each launch's streamer program is written
  during the previous launch.

**`hadamard_reordered` L3 layout (`flattenB`).** The partition-2 IS-core reads
its `B` input (the `2·L2 × L1·dModel` stacked re/im matrix) in `flattenB`
(`K_M_N`) order: the `2·L2` contraction rows are split into `2·L2/seqLenUnroll`
K-tiles laid out **outermost**, each followed by its full `L1·dModel` N-sweep.
The CMul emits one `seqLenUnroll`-element block per beat (one k2-group of a fixed
`(l1, d)`), so the fused W3 write's four temporal levels `[k2-group, l1, M-tile, d]`
place each block at its tile-local `flattenB` position `((k2g·dModel_tile + d)·L1 + m)`.
A tile's k2-group is then one contiguous run of `dModel_tile·L1` blocks that lands in
L3 at `(k2g·dModel + d0)·L1` — one 1D DMA per k2-group and re/im half, for any `L2`
(for `L2 == seqLenUnroll` there is a single k2-group and the layout is plain col-major).
Phase B then reads each K-slice as a contiguous L3 chunk.

| Tensor                            | Phase | Lifecycle                                                          |
| --------------------------------- | ----- | ------------------------------------------------------------------ |
| `weight1`, `weight2`              | A / B | **shared** — preloaded once, sliced per tile via base-pointer move |
| `twiddles`                        | A     | **shared** — depends only on `(l1, l2)`, not `d`                   |
| `in_tile`                         | A     | **tiled** — per-tile dModel-slice, ping-pong against the DMA       |
| `partition1 slot`                 | A     | **tiled** — `[psum (K_1 > 1) | re quarter | im quarter]`, single   |
| `had_reord_a_tile`                | A     | **fallback only** — per-tile CMul output, ping-pong                |
| `zero`                            | A / B | **shared** — 64 B block, K-step-0 psum source of every accumulation |
| `hadamard_reordered_l3`           | A→B   | **L3 spill** — im half (direct) or all of it (fallback); unused when resident |
| `had_reord_b_ktile`               | A / B | K-tile slot; direct: the re half, written by the CMul              |
| `im region`                       | A / B | direct: im half; under the psum unless resident                    |
| `partition2_out`                  | B     | **FULL accumulator** — psum across K-steps, final FFT output       |

**Verification.** `partition2_out` is sample-checked in TCDM; the L3 copy of
`hadamard_reordered` is checked only in the fallback mode (in direct mode its re
half never reaches L3).

## `fft-3way` (3-way, `L = L1 · L2 · L3`)

Seven accelerator stages in order:

1. **partition 1** — IS-core (bank-transposed output).
2. **hadamard 1** — SIMD CMul against `twiddles1`.
3. **reorder 1** — SIMD Noop deinterleave.
4. **partition 2** — IS-core (bank-transposed output).
5. **hadamard 2** — SIMD CMul against `twiddles2`.
6. **reorder 2** — SIMD Noop deinterleave.
7. **partition 3** — IS-core (plain mode). Produces the FFT output.

All buffers fit in TCDM at once; no L3 spill.

| Tensor                                 | Role                                  |
| -------------------------------------- | ------------------------------------- |
| `weight1`, `weight2`, `weight3`        | partition GeMM weights (in)           |
| `in`                                   | DFT input (in)                        |
| `twiddles1`, `twiddles2`               | hadamard twiddles (in)                |
| `partition{1,2,3}_out`                 | stage outputs (intermediates / final) |
| `hadamard{1,2}_out`                    | CMul outputs (intermediates)          |
| `hadamard{1,2}_packed`                 | reorder outputs (intermediates)       |

## `fft-3way-tiled` (3-way, **outer dModel-tile**)

`dModel` is the independent batch axis of every partition (`N_i = dModel·…`,
weights/twiddles broadcast over `d`). So instead of tiling each phase
differently, the **whole `fft-3way` kernel is run once per dModel-slice**
of `dM = dModel/nb_tiles_A` channels. Every intermediate buffer shrinks to
`1/nb_tiles_A` and the pipeline runs entirely in TCDM per slice — no
inter-phase L3 spill. (A per-phase regime — Phase A dModel-tiled, B un-tiled, C
K-tiled — would keep *full* Phase-B/C buffers (`partition{2,3}_out` are full BF16
activations = `~32 KiB · dModel`) that blow past the 512 KiB TCDM for any realistic
`dModel`, e.g. 3072 KiB at `dModel=96`.)

Per outer slice (`nb_tiles_A` = number of slices, must divide `dModel`):

1. For each l3-tile (processed in **descending** order), DMA-gather the tile's input
   + twiddles into contiguous tile-local buffers (for `nb_l3 = 1` this is the whole
   `dM`-channel slice).
2. Run the 4-step kernel (partition1 → hadamard1 → partition2 → hadamard2, each
   hadamard with the fused re/im deinterleave write) per l3-tile; hadamard2 writes
   the tile's `[re|im]` K-blocks straight into the full H2 (its W3 split stride is the
   im-region offset, its base the tile's K-block). Then run
   **partition3** as a K-tiled (over `nb_l3`) accumulation reading that H2.
3. **Scatter** `partition3_out` into its d-slice of the full L3 output. The output
   is flattened `K_M_N` (`d` outer in the column axis, `Mu = seqLenUnroll`), so a
   d-slice is `M_3 = 2·L3/seqLenUnroll` strided row-blocks, **not** one contiguous
   chunk — a 2-D DMA (`repeat = M_3 = out_nblk`, `dst_stride = out_block_full`,
   `src_stride = out_block_slice`) places it correctly. The block sizes are the
   **real (FP8) row-block bytes** (`out_block_{full,slice} = {dModel,dM}·L1·L2·seqLenUnroll`),
   **not** `length_partition3_out / M_3`: `partition3_out`'s final type is FP8, which
   the IS-core zero-pads to the BF16 psum footprint (`padWithZeros`), so each
   per-slice buffer is `[real | zeros]` and the padded length is 2× the real data.
   Dividing the padded length by `M_3` would make each block straddle two `m2` row-blocks
   and scramble `d` vs `m2`.

The full output is assembled in L3 and verified there (scalar reads).

**No psum zero-fills.** Every IS-GEMM read-accumulates its psum through R13/W3, so
each accumulation needs a zero start. Instead of DMA zero-fills, every launch covers
at most 2 K-steps and the launch that *opens* an accumulation reads its K-step-0
psum from a resident **zero buffer**: R13's base is the zero buffer and its K-stride
is `psum − zero`, so K-step 1 (and every later launch of the same accumulation, with
K-stride 0) reads the psum itself. gemm2 and the partition-3 chunks have 2 K-steps
by construction; gemm1 (`K_1 = L1/16`) is K-chunked into `nb_k1 = ⌈K_1/2⌉` launches
like partition 3 (`NO_REQUANT` chunks, requant + transpose on the last).

**No output zero pad.** The core pads a requantised FP8 result with as many zero
beats as real ones (the BF16 psum footprint). Every requantising launch bounds W3 to
the psum K-steps plus the **real** output beats, which skips that half of the write
phase. W3 writes the output **behind** the psum (R13 keeps its own bounds), so a
buffer is `[psum K-step 0 (2-K-step launches only) | FP8 output]`. The padder is
left holding `stale_beats = 5` zero beats in the W3 path (writer FIFO 4 + output
register 1; a property of the RTL — too high a count hangs, too low fails the
check). The next launch is always SIMD, started **core before streamer** with zeroed
shape CSRs, which resets the padder and routes the stale beats through the SIMD
output path:

- cmul1 / cmul2 take them as a 5-beat prefix of their W3 program (base −5 beats,
  bound +5). The re prefix lands below the target (pad bytes, or the next-lower
  l3-tile's block, written later because tiles run in descending order); the im
  prefix lands in the re half's tail before that is written (cmul1) or in the
  `h_gap` between H2's re and im regions (cmul2). Partition 3 skips the gap through
  its R12 K-stride (`nb_l3 = 1`) or its im-chunk base.
- after partition 3 a W3-only SIMD launch (R7/R13 bounds 0) drains them into pad
  bytes, so the next GEMM (or the next program) starts clean.

**De-aliased CMul inputs.** gemm1/gemm2 lay their psum and FP8 output out in
**quarters** of `q_stride = Lt·dM + 32` bytes (BF16 K-step = 4 quarters, FP8 output
= re + im quarter; R13/W3 `[q, 4·K]`). The CMul's R7 reads re and im `q_stride`
apart, so the four words of a beat sit in four different banks; with the plain
`Lt·dM` split (a multiple of 256 B) re and im hit the same bank every beat and
cmul1 ran at half rate.

**TCDM layout** (`memory_model.py` `plan()`, offsets exported to `data.h`):
`[weights | pad | H2_full (re, gap, im) | zero | pad | in | tw1 | tw2 | P+F | pad | H2c]`.
`P+F` is the gemm1/gemm2 psum + output (6 quarters). With `nb_l3 = 1` nothing is
prefetched into `in` before gemm2 ends, so `H2c` overlays it. Partition 3's psum
**P3** (full BF16, `2·L·dM·2`) overlays the dead `P+F`/`H2c` scratch but stays above
`in`/`tw1`/`tw2`, and its FP8 output sits behind it, clear of everything the next
slice's gemm1 + cmul1 write (**hidden** layout). The zero buffer is P3-sized when
that fits, so partition 3's first read comes from it too; otherwise it is `P`-sized
and P3 is zero-filled by DMA once per slice. When the hidden layout does not fit,
`plan()` falls back to the **compact** one: P3 overlays all the scratch from `in` on,
its last launch keeps the zero pad and writes the output in place (no stale beats),
and the scatter and the next slice's gathers run serially after it.

| Tensor | Lifetime | Notes |
| --- | --- | --- |
| `weight1/2/3` | all slices | **shared** — preloaded once, broadcast over `d` |
| `zero` | all slices | K-step-0 psum source of every accumulation |
| `in_tile`, `tw1_tile`, `tw2_tile` | per l3-tile | gathered from `dft_in`/`twiddles` |
| `P+F` (partition psum + output) | per l3-tile | 6 quarters; gemm1→cmul1, gemm2→cmul2 |
| `H2c` (cmul1 out, deinterleaved) | per l3-tile | FP8 `2·Lt·dM` |
| `H2_full` (`[re|gap|im]` partition-3 input) | stages 1-4 → partition3 | FP8 `2·L·dM`, written by cmul2 |
| `P3` (partition-3 psum + output) | partition3 → scatter | BF16 `2·L·dM·2` + FP8 half behind it |
| `output` (full `partition3_out`) | L3 | assembled by the per-slice 2-D scatter |

**Latency hiding (DMA + CSR).**

- **Streamer programs behind the accelerator.** The streamer latches its config at
  `start`, so every launch's streamer-CSR writes are issued while the previous
  launch runs.
- **Blocking starts.** A start CSR fires on the write and the write blocks until the
  unit is idle, so a GEMM launch is `streamer start, core start, delayed-R11 start`
  behind a core-busy poll; only the SIMD launches (core first) poll the streamer.
- **DMA behind compute.** The tile's `tw2` gather rides behind gemm1+cmul1, the next
  tile's `in`/`tw1` gathers behind gemm2+cmul2, the next slice's first gathers behind
  partition 3, and a slice's output scatter behind the next slice's first
  gemm1+cmul1. Only the first gathers and the last scatter are serial (hidden
  layout).

The residual Snitch overhead is the per-invocation pipeline fill/drain of the small
accelerator invocations: consecutive steps have true data deps *and* share the
R13/W3 ports, so no streaming-chain is possible, and it shrinks only with fewer
invocations, i.e. the largest `dM` that fits the TCDM.

**Verification.** Only the final `partition3_out` is byte-checked (±1-LSB). Slicing
is **exact**: the per-slice kernel is the un-tiled `fft-3way` kernel run on `dM`
channels, and every quantization (BF16 partitions, FP8 hadamards/output) is
per-element — no scale depends on the `dModel` grouping — so a slice's bytes equal
the same channels of the full-`dModel` run for any `nb_tiles_A`.

The small residual (`dModel=96` `dM=12` → ~2/25) is the FFT DFT kernel's intrinsic
HW-vs-Scala-model FP8 rounding floor: many FFT outputs are near-zero and land on
FP8 rounding boundaries, so a few round-to-zero or flip ±1 LSB. The 2-way
`fft-tiled` shows the same floor (~1/50); `einfft` (no DFT-matmul rounding) hits
0/100. It is independent of `nb_tiles_A`, so prefer the largest `dM` that fits.

## `fft-3way-L8` (3-way with a factor-8 axis, `L3 < seqLenUnroll`)

`fft-3way-tiled` needs every `Lx` a multiple of `seqLenUnroll` (=16). `fft-3way-L8` adds an
`L3 < 16` axis (e.g. `seqLen = 2048 = 16·16·8`, `L3 = 8`) by **padding `m3`**: stages 1–2 run
at `L3t = seqLenUnroll = 16` with the real `L3` m3 gathered into pre-zeroed buffers, so the
`(16-L3)` pad m3 stay zero through the linear DFT+twiddle stages and the real results land at
m3 `0..L3-1`. Then the real `L3` partition-3 `B` is extracted from the `L3t=16` reorder2 output
and partition 3 runs at the real `L3` (a plain GEMM, fine at any size). `nb_l3 = 1` in this mode.

Two `L3 < seqLenUnroll`-specific points (both no-ops for `L3 ≥ 16`, so the other 3-way apps are
unchanged):

1. **twiddles2 padding.** `twiddles2` is written via `simdInterleaveRealImag`, which groups 16
   lanes; with only `L3` m3 per `k2` it would pack `16/L3` different `k2` into one group and the
   per-`k2` gather would mis-read it. So the generator pads each `k2` row's m3 to `seqLenUnroll`
   (zeros) before interleaving — one `k2` per group again. (`twiddles1`/`hadamard1` are unaffected
   because tw1's index mixes m3 with m2.)
2. **B extract.** At `L3t=16` partition-3 sees `K=2`, so reorder2 emits `B` region-split
   `[re region | im region]`, each a per-`N` block of `L3t` m3 (`L3` real + pad), `N`-stride
   `L3t`. The real `B` (`K=1`) is `[N][L3 re, L3 im]` interleaved (`N`-stride `2·L3`). The extract
   copies the first `L3` re-m3 (re region) and `L3` im-m3 (im region at `+Lt·dM`) into each packed
   real `N`-group.

Passes the FP8 floor at `L3=8`. Only `L3` can take the small factor: `L1` must be a multiple of
`seqLenUnroll`, and `L2 < 16` hangs (the gemm2 `B`-reorder needs an `m2`-block of 16).

## `fft-4way` (4-way, `L = L1·L2·L3·L4`)

Generalises `fft-3way` to four sub-DFTs with three twiddles between them: `partition1 →
hadamard1 → reorder1 → partition2 → hadamard2 → reorder2 → partition3 → hadamard3 → reorder3 →
partition4`. Partitions 1–3 are bank-transposed (`ISGEMM_SQ_TRANSPOSE`, each feeds the next
SIMD CMul); partition4 is plain (host-read output). Index conventions and twiddles are the
recursive extension of the 3-way (see `memory_layouts/09_fft.md` §9.15).

**Contraction-order chip layout.** The single design idea that makes this work: lay out the
trailing axes `(m2, m3, m4)` in *contraction order* — `m2` innermost, then `m3`, then `m4` —
in the on-chip byte layout (the host `dft_in` is pre-shuffled by datagen, the chip never
shuffles). Then partition2 contracts `m2`, partition3 contracts `m3`, partition4 contracts
`m4`, and each contracted axis is the innermost of the trailing group at its stage. Stages 1–2
keep both `m3,m4` in the trailing, so their chip layout uses the combined `jc = m4·L3 + m3`
(m3 inner) which maps to the math index `jm = m3·L4 + m4`; stages 3–4 have only `m4` left.

**reorder2 needs a transpose.** reorder1 and reorder3 are plain block-swap deinterleaves (the
contracted axis is already innermost, so the SIMD NOOP just splits re/im). reorder2 is the
exception: partition3 contracts `m3`, but after partition2/cmul2 the data has `m4` innermost, so
`m3` must be gathered to the K-axis — an `m3↔m4` transpose. The bank-based streamers cannot do
this (a bank is a fixed run of contiguous bytes; a transpose needs a strided scatter). The
un-tiled `fft-4way` does it as a scalar C loop (it is a kernel-validation harness, not a
performance target).

`fft-4way` keeps every buffer resident, so it only fits small `dModel` at the minimum valid
`L = 8192` (`L1=16, L2=L3=L4=8`); use it to validate the kernel. Residual sim errors are the
FFT FP8 rounding floor (near-zero outputs landing on FP8 boundaries), cascaded across four
partitions — same nature as the 3-way's `~2/25` floor.

