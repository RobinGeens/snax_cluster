# 4. Mamba main: `main`, `main-full`, `main-tiled` and the isolation apps

> [All dataflow pages](README.md)

> Byte layouts of every Phase 1 / Phase 2 buffer:
> [memory_layouts/07 — per-mode reference](../../../chisel-ssm/docs/memory_layouts/07_mode_reference.md),
> [04 — SUCFormat](../../../chisel-ssm/docs/memory_layouts/04_suc_format.md),
> [05 — xProj format](../../../chisel-ssm/docs/memory_layouts/05_xproj_format.md),
> [06 — delta-weight split](../../../chisel-ssm/docs/memory_layouts/06_delta_weight.md).

The Mamba block runs as two SimbaCore launches:

- **Phase 1**: a "side" path that produces `conv_out` and an IS-core output
  `xProj` (the `(dt, B, C)` projection).
- **Phase 2**: the main path. Inside one P2 launch, the OS-core, Switch-
  core, SU-core, and IS-core all run concurrently. The true on-chip wire
  bypasses are OS-core → Switch-core in Phase 1 and Switch-core → SU-core
  (the `delta` input) in Phase 2. The OS-core output `z` and the SU-core
  output `y` do round-trip TCDM: `z` via W0 → R10 and `y` via W2 → R11,
  paced by the R10/R11 safe-to-start gauges.
  The SUC and the IS-core read these tensors in another order than they are
  written, so each reader waits for a start count. The datagen derives it as the
  larger of one window (the full sequence for `dInnerUnroll` channels) and the
  lead that lets producer and consumer end together, plus a margin for bank
  contention. `safe_to_start_r10/r11` in `params_in.hjson` override it.

**Cross-phase buffer sharing.** Phase 1's outputs are Phase 2's inputs:

- Phase 1 IS-core out (`xProj`) is consumed as Phase 2 Switch-core input
  (`dt_in`).
- Phase 1 Switch-core out (`conv_out`) is consumed as Phase 2 SU-core input
  (`x`).

No re-DMA between phases; the buffers stay at the same TCDM address.

## Tensors

### Phase 1

| Tensor          | Role                                     | Origin             |
| --------------- | ---------------------------------------- | ------------------ |
| `oscore_in`     | OS-core input A                          | DMA from L3        |
| `oscore_weight` | OS-core weight B                         | DMA from L3        |
| `conv_weight`   | Switch-core weight                       | DMA from L3        |
| `conv_bias`     | Switch-core bias                         | DMA from L3        |
| `iscore_weight` | IS-core weight                           | DMA from L3        |
| `iscore_bias`   | IS-core bias (loaded into the psum slot) | DMA from L3        |
| `conv_out`      | Switch-core output                       | produced in P1     |
| `iscore_out`    | IS-core output `xProj`                   | produced in P1     |

### Phase 2

| Tensor              | Role                                  | Origin                                |
| ------------------- | ------------------------------------- | ------------------------------------- |
| `oscore_in`         | OS-core input A                       | **shared from P1** (no re-DMA)        |
| `oscore_weight`     | OS-core weight B                      | DMA from L3                           |
| `dt_in` / `BC`      | Switch-core input (`xProj`)           | **shared from P1** (= `iscore_out`)   |
| `dt_weight_1/2`     | Switch-core weights                   | DMA from L3                           |
| `dt_bias`           | Switch-core bias                      | DMA from L3                           |
| `x`                 | SU-core input                         | **shared from P1** (= `conv_out`)     |
| `A`, `D`            | SU-core state matrices                | DMA from L3                           |
| `iscore_weight`     | IS-core weight                        | DMA from L3                           |
| `iscore_bias`       | IS-core bias                          | DMA from L3                           |
| `z`                 | OS-core output (W0 → R10 via TCDM)    | produced in P2                        |
| `y`                 | SU-core output (W2 → R11 via TCDM)    | produced in P2                        |
| `iscore_out`        | IS-core final output                  | produced in P2                        |

## `main` and `main-full`

Both run Phase 1 → Phase 2 untiled. They differ only in the parameter set
their data generator produces. While Phase 1 computes, the DM core
overlaps the DMA-in of Phase 2's tensors.

## `main-tiled`

Both phases are **dInner-tiled**. dInner is the IS-core's reduction axis, so its
psum buffers stay full in TCDM and accumulate across the tiles as in
[`isgemm-tiled`](02_iscore_kernels.md#isgemm-tiled).
Phase 1 completes fully, then Phase 2 starts. Phase 2 reuses Phase 1's
ping-pong region for its own ping-pong, since Phase 1 is done with it.

| Lifecycle                          | Phase 1 tensors                                              | Phase 2 tensors                                                                                |
| -------------------------------    | ------------------------------------------------------------ | ---------------------------------------------------------------------------------------------- |
| **shared / full**                  | `oscore_in`, `iscore_out_P1`                                 | `oscore_in`, `dt_in` (= P1 `iscore_out_P1`), `iscore_out_P2`                                   |
| **tile-sized in TCDM, full in L3** | `conv_out`                                                   | `x` (= P1 `conv_out`), `z`, `y`                                                                |
| **tiled, ping-pong**               | `oscore_weight`, `conv_weight`, `conv_bias`, `iscore_weight` | `oscore_weight`, `dt_weight_1`, `dt_weight_2`, `dt_bias`, SU-core `A` and `D`, `iscore_weight` |

### Memory-saving tricks

- **`x` (= `conv_out`) staged through L3.** TCDM holds a 2-slot
  ping-pong; the full tensor lives in L3. P1 spills each `conv_out` tile to
  L3 in the last stage of its
  [three-stage pipeline](08_performance_optimization.md#41-three-stage-pipelined-loop);
  P2 DMA-ins an `x` tile from L3 together with the SUC's weights.
- **`z` and `y` tile-sized in TCDM.** Each has a 2-slot ping-pong. A slot is
  written in one P2 launch, read in the next one, and spilled to L3 during that
  second launch. Only the verification reads the L3 copy.

**`iscore_out_P1` is a single buffer**, although P1 transposes its output: the
transposer only acts on the last K-step of the final tile
([layouts 02 §2.5](../../../chisel-ssm/docs/memory_layouts/02_gemm_layouts.md#25-requant-and-transpose-of-the-is-core-output)), and
all earlier psums stay in the standard layout. R13 and W3 can therefore share it.

**Streamer bounds.** `datagen.py` emits one configuration per phase, each covering the
`K_i` K-steps of one tile (`M1_R*_tb` for P1, `M2_R*_tb` for P2).

**Phase 1**: `nb_tiles` kernel calls (`M28_PHASE1_NO_REQUANT`, final tile
`M1_PHASE1`), the three cores chained on-chip within each call.

**Phase 2: skewed launches.** Inside one P2 kernel the SUC trails the
OS-core (it needs `z`, R10 gauge) and the IS-core trails the SUC (it needs
`y`, R11 gauge; its row-major reads need almost the whole scan), so a
single-tile launch would run the three cores largely one after another.
`main-tiled` therefore runs the cores on **different dInner tiles** in the
same launch: launch `l` computes OS-core tile `l` → `z[l&1]`, switchCore+SUC
tile `l-1` (reading the finished `z[(l-1)&1]`) and IS-core tile `l-2` (reading
the finished `y[l&1]`). Every reader's input is complete when the launch
starts, so both delayed readers are released at START (no gauge polling) and
the launch runs at the slowest core's rate.

| Launch `l`               | Mode                      | Cores                                           |
|--------------------------|---------------------------|-------------------------------------------------|
| `0`                      | `M3_OSGEMM`               | OS-core tile 0                                  |
| `1`                      | `M33_PHASE2_NO_ISCORE`    | OS-core tile 1, SUC tile 0                      |
| `2 … nb_tiles-1`         | `M29_PHASE2_NO_REQUANT`   | OS-core `l`, SUC `l-1`, IS-core `l-2`           |
| `nb_tiles`               | `M29_PHASE2_NO_REQUANT`   | SUC `nb_tiles-1`, IS-core `nb_tiles-2`; the OS-core re-runs the last weight slot into the dead z slot (no mode drops only the OS-core) |
| `nb_tiles+1`             | `M4_ISGEMM`               | IS-core tile `nb_tiles-1`, requant              |

Idle cores are switched off by the mode; their streamer ports are disabled
with a zero temporal bound. Total: `nb_tiles + 2` launches, the two
pipeline-fill and two pipeline-drain launches partially occupied. The
`safe_to_start_r10/r11` knobs do not apply to this app.

`nb_tiles` is a free choice (must divide `dInner / dInnerUnroll`), trading off
DMA-tile size against kernel-launch overhead.

## `main-tiled-unfused`

`main-tiled` without layer fusion, for the fusion ablation. Phase 1, the
tensors, the tiling, the TCDM slots and the streamer bounds are those of
`main-tiled` (the data generator and its sbt cache are shared). Phase 2 runs
its three stages one after another, each as a pass over all `nb_tiles`
tiles:

| Pass | Mode                                            | Cores                 | Ports on                | Tile in from L3 | Tile out to L3 |
|------|-------------------------------------------------|-----------------------|-------------------------|-----------------|----------------|
| `0`  | `M3_OSGEMM`                                     | OS-core               | R0, R1, W0              | -               | `z`            |
| `1`  | `M27_SUC_ONLY`                                  | Switch-core and SUC   | R2-R10, W2              | `x`, `z`        | `y`            |
| `2`  | `M5_ISGEMM_NO_REQUANT`, last tile `M4_ISGEMM`   | IS-core               | R11-R13, W3             | `y`             | -              |

Each pass pipelines like Phase 1 over the two ping-pong slots: the DM core
loads tile `i` (weights and the L3 inputs), the kernel runs tile `i-1`, and
the DM core spills the output tile `i-2` to L3. The other passes' ports are
off (zero temporal bound). The delayed readers R10 and R11 are released
at START, because their tile is complete in TCDM before the launch.

`z` and `y` thus make a round trip through L3 per tile, which `main-tiled`
avoids: there, the cores consume them from TCDM within the skewed launches,
and the spills to L3 only serve the verification. The program prints the
SimbaCore cycles of each pass (`Simbacore Phase2 passes`) next to the Phase 1
and Phase 2 sums.

## Phase and core isolation apps

- **`P1-tiled-D`**: P1 alone, dInner-tiled and double-buffered, with the full IS-core psum resident.
- **`P2-tiled-D`**: P2 alone, dInner-tiled and double-buffered, with the full IS-core psum resident.
- **`suc-only`**: the SUC alone, to look at the
  [`BC` bank conflict](../../../chisel-ssm/docs/memory_layouts/05_xproj_format.md#55-bc-bank-conflict-padding-padmatrices).
  The app overwrites the `BC` stride with an incorrect one, only to check the utilisation without
  the conflict.
- **`SUC-tiled`**: the SUC alone, dInner-tiled, with a bank-padded `BC`.

## Long sequences

`main-tiled` keeps `oscore_in` (`L·dModel`), `iscore_out_P1` (`L·xProjDim`, BF16) and `iscore_out_P2`
(`L·dModel`, BF16) resident, which bounds its `seqLen`. The apps for long sequences remove these
buffers one by one:

| What no longer grows with `seqLen` | How | App |
| --- | --- | --- |
| `oscore_in` | async input ring | `main-tiled-oscore` ([9](09_async_tiling.md)) |
| `iscore_out_P1` | async psum ring | `main-tiled-iscore` ([9](09_async_tiling.md#output-side-ring-psum)) |
| `BC`, `x`, `z` and `y` of the SUC | async rings | `suc-async` ([12](12_suc_async.md)) |
| every buffer of the SUC | L-tiles with state carry | `suc-carry` ([13](13_suc_carry.md)) |
| every buffer of P2 but the output psum | L-tiles with state carry, output projection as its own phase | `p2-carry` ([15](15_p2_carry.md)) |
