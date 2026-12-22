# 4. Mamba main: `main`, `main-tiled`, `main-full`, `suc-only`

> **All pages:**
> [README](README.md) ·
> [1. OS-core kernels](01_oscore_kernels.md) ·
> [2. IS-core kernels](02_iscore_kernels.md) ·
> [3. SIMD / RMSNorm kernels](03_simd_kernels.md) ·
> **4. Mamba main (this page)** ·
> [5. FFT family](05_fft.md) ·
> [6. EinFFT MLP](06_einfft_mlp.md) ·
> [7. VMamba SS2D](07_vmamba.md) ·
> [8. Performance optimization](08_performance_optimization.md) ·
> [9. Async tiling](09_async_tiling.md) ·
> [12. SUC async](12_suc_async.md) ·
> [14. RMSNorm tiled](14_rmsnorm_tiled.md) ·
> [20. Bank-conflict-free double GEMM](20_double_gemm_conflict_free.md) ·
> [21. Conv downsample (im2col GEMM)](21_conv_downsample.md)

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

Both phases are **dInner-tiled**. The IS-core psum buffers stay FULL in
TCDM and accumulate across tiles in place (non-final tiles in no-requant
mode, final tile applies the requant — same trick as `isgemm-tiled`).
Phase 1 completes fully, then Phase 2 starts. Phase 2 reuses Phase 1's
ping-pong region for its own ping-pong, since Phase 1 is done with it.

| Lifecycle                          | Phase 1 tensors                                              | Phase 2 tensors                                                                                |
| -------------------------------    | ------------------------------------------------------------ | ---------------------------------------------------------------------------------------------- |
| **shared / FULL**                  | `oscore_in`, `iscore_out_P1`                                 | `oscore_in`, `dt_in` (= P1 `iscore_out_P1`), `iscore_out_P2`                                   |
| **tile-sized in TCDM, FULL in L3** | `conv_out`                                                   | `x` (= P1 `conv_out`), `z`, `y`                                                                |
| **tiled, ping-pong**               | `oscore_weight`, `conv_weight`, `conv_bias`, `iscore_weight` | `oscore_weight`, `dt_weight_1`, `dt_weight_2`, `dt_bias`, SU-core `A` and `D`, `iscore_weight` |

### Memory-saving tricks

- **`x` (= `conv_out`) staged through L3.** TCDM holds a 2-slot
  ping-pong; the FULL tensor lives in L3. P1 spills each `conv_out` tile to
  L3 two iterations after it is written (3-stage pipeline: weight-in / kernel
  / spill); P2 DMA-ins `x_tile[i]` from L3 alongside loading weight tile `i`.
- **`z` and `y` staged through L3.** Tile-sized ping-pong in TCDM (W0/W2
  write, R10/R11 read within the same P2 kernel call), then DMA'd out to L3
  after the kernel. Verification reads from L3.

**Why `iscore_out_P1` uses a single buffer (no psum/final split).**
The BankTransposer is gated on `isCoreOutIsFinal`
([MambaCore.scala:361](../../../chisel-ssm/src/main/scala/mambacore/MambaCore.scala#L361)):
intermediate K-steps accumulate in standard layout, and the transposer
only fires on the hardware's internal final K-step. This is the same
mechanism the untiled `main` program relies on. Within a single
`M1_PHASE1` invocation with K_i K-steps, the first K_i-1 steps
write standard-layout psums via W3 and the last step writes the
transposed+requantized output — so R13 and W3 can safely share one
buffer.

**Kernel-call layout.** `datagen.py` emits two streamer bound
configurations (one per phase), each covering `K_i` K-steps per kernel
(`M1_R*_tb` for P1, `M2_R*_tb` for P2). Non-final tiles run in NO_REQUANT
mode; HW's `isCoreOutIsFinal` gate applies requant (and bank-transpose in
P1) to just the last K-step of the final tile's invocation.

**Phase 1**: `nb_tiles` kernel calls (`M28_PHASE1_NO_REQUANT`, final tile
`M1_PHASE1`), the three cores chained on-chip within each call.

**Phase 2: skewed launches.** Inside one P2 kernel the SUC trails the
OS-core (it needs `z`, R10 gauge) and the IS-core trails the SUC (it needs
`y`, R11 gauge; its row-major reads need almost the whole scan), so a
single-tile launch serialises the three cores to ~2.3× the one-core time.
`main-tiled` therefore runs the cores on **different dInner tiles** in the
same launch: launch `l` computes OS-core tile `l` → `z[l&1]`, switchCore+SUC
tile `l-1` (reading the finished `z[(l-1)&1]`) and IS-core tile `l-2` (reading
the finished `y[l&1]`). Every reader's input is complete when the launch
starts, so both delayed readers are released at START (no gauge polling) and
the launch runs at the slowest core's rate. The z/y ping-pong slots are
consumed one launch after they are written and spilled to L3 during that
launch; the per-tile DMAs are the same as before, shifted by the skew.

| Launch `l`               | Mode                      | Cores                                           |
|--------------------------|---------------------------|-------------------------------------------------|
| `0`                      | `M3_OSGEMM`               | OS-core tile 0                                  |
| `1`                      | `M33_PHASE2_NO_ISCORE`    | OS-core tile 1, SUC tile 0                      |
| `2 … nb_tiles-1`         | `M29_PHASE2_NO_REQUANT`   | OS-core `l`, SUC `l-1`, IS-core `l-2`           |
| `nb_tiles`               | `M29_PHASE2_NO_REQUANT`   | SUC `nb_tiles-1`, IS-core `nb_tiles-2`; the OS-core re-runs the last weight slot into the dead z slot (no mode drops only the OS-core) |
| `nb_tiles+1`             | `M4_ISGEMM`               | IS-core tile `nb_tiles-1`, requant              |

Idle cores are switched off by the mode; their streamer ports are disabled
with a zero outer temporal bound. Total: `nb_tiles + 2` launches, the two
pipeline-fill and two pipeline-drain launches partially occupied. The
`safe_to_start_r10/r11` knobs do not apply to this app.

`nb_tiles` is a free choice (must divide `dInner / dInnerUnroll`), trading off
DMA-tile size against kernel-launch overhead.

### Possible further tricks (not yet implemented)

- L-tile `iscore_out_P2` by splitting P2 into the `PHASE2_NO_ISCORE` mode
  (`M33_PHASE2_NO_ISCORE`, already used by `p2-carry`) + IS-core-only
  kernel calls. Frees the `L*dModel*2` buffer.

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
off (zero outer temporal bound). The delayed readers R10 and R11 are released
at START, because their tile is complete in TCDM before the launch.

`z` and `y` thus make a round trip through L3 per tile, which `main-tiled`
avoids: there, the cores consume them from TCDM within the skewed launches,
and the spills to L3 only serve the verification. The program prints the
SimbaCore cycles of each pass (`Simbacore Phase2 passes`) next to the Phase 1
and Phase 2 sums.


## Phase / core isolation apps

- **`P1-tiled-D`** — P1 alone, dInner-tiled and double-buffered. IS-core out psum is fully resident
- **`P2-tiled-D`** — P2 alone, dInner-tiled and double-buffered. IS-core out psum is fully resident
- **`suc-only`** Only SUC, used to demonstrate the bank-conflict hit it `BC`. The regular (unpadded) memory layout gives
  bank conflicts in `BC` because the spatial stride of BC is 16 banks, so every two elements come from the same bank. 
  In this app, we overwrite the stride with an incorrect one, just to verify utilization.
- **`SUC-tiled`** Only SUC, dInner-tiled. Uses a correct bank-padded `BC` stride.


## Enabling large seqLen

`main-tiled` cannot be expanded to large seqLen because it assumes `iscore_out_P1` (size `L*xProjDim`), `iscore_out_P2` (size `L*dModel`) and `oscore_in` (size `L*dModel`) remain in TCDM.

### IS-core psum sizes

To mitigate the IS-core output sizes, we have 3 options:

A1. **Split SSM in L:** Split P1 and P2 in half over seqLen. However, this is completely impossible because it requires the
   intermediate SSM states to be read out and restored during the second half. P1 and P2 must always be fully
   completed.

A2. **Async tiling on psums:** Tile the IS-core output dimension N (xProjDim in P1, dModel in P2). The outer loop is still the dInner tiles,
   inner loop is the N-tiles. However, since this tensor is a BF16 psum, we need to load all N-tiles (i.e. the whole
   psum matrix) in and out for every reduction dimension tile K (tile in dInner, i.e. `n_tiles`).
Feasibility check:
- The full psum tensor needs to be transferred 2*n_tiles times -> data = 2*n_tiles*2*L*N bytes.
- The total compute time L*dInner*N / (dInnerUnroll*dModelUnroll) = L*dInner*N / 384
- Required bandwidth > 1536*n_tiles / dInner
-> Certainly feasible.

A second complication is that in `main-tiled`, P1 IS-core bank-transposes its output, both via the bank-transpose and
by scattering the transposed output over the full-size buffer. If we tile in xProjDim, the full-size buffer is no
longer available and the destination address is in L3, not TCDM. For this reason, we omit the P1 scattering and
write to L3 contiguously.
We assume the address reordering is done by the DMA engine or off-chip.

A third complication is that we need to support async tiling in some way. We cannot simply re-launch Simbacore, because we
cannot control the IS-core and other cores independently, and all streamers are fired as one. See docs/dataflow/09_async_tiling.md.

A3. **P1** Split whole phase in L. This simply means we do the full P1 kernel call for every seqLen tile. The downside
   is that we lose the weight-reuse on the projection weight matrices, and we need to load in the full weight
   matrices for every seqLen tile, costing extra energy. However, the weight matrices are significantly smaller that the input tensor, so this is still cheaper than the alternative. The same bank-transpose complication applies here.
Not implemented yet.

A4. Do IS-gemm in a separate program. 
**P2**: We would tile the SUC outputs directly to L3. This way, we loose the SUC/IS-core 
overlap. However, the overlap is diminishing anyways, because 1) we have a safe-to-start delay, which can be 50% of the
compute time for small dInner tiles; and 2) for smaller dModel, the IS-core computation is negligible compared to the SUC
computation. What we win is that we can compute the output projection on OS-core and IS-core in parallel.
**P1**: For xProj, we would lose more because here all cores are nicely coupled. However, the xProj IS-core tiles are smaller,
yet we will have to pace the transfers at the OS-core side (slower), so we have more compute available. The ration 
DMA/compute time becomes xProjDim/dModel. Not a problem if we split in L (A3).

### OS-core input sizes

B1. Tile the OS-core input tensor in seqLen.

B2. **P1** split whole phase in L.

B3. **P2** Do the OS-gemm in a separate program. How much we loose depends on how much we can let OS-core and SUC overlap.


### Combined strategy

Preferred:
- Split P1 in L: we gain nothing from keeping P1 monolithic for L>>D  (A3+B2) 
- Exclude IS-gemm from P2, so SUC writes to L3 directly, and we can compute the out proj on os/is-gemm (A4)
- Async-tile the OS-core input (B1)

Fallback:
- Isolate OS-gemm in P2

Infeasible:
- Async IS-gemm and OS-gemm in P2: DMA cannot sustain this -> loose overlap benefit



