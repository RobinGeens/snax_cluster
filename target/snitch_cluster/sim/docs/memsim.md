# memsim internals

> Build, run, flags and environment variables: [README](../README.md).

`memsim` predicts the timing of the memory transfers of an app: bank conflicts, DMA latency and bandwidth, streamer
FIFOs and the pace of the accelerator. It moves real data, so it can also check memory layouts.

## Architecture

Two layers run together, and the C program drives both:

```
 .elf ─> [interp: dual-hart RV32IMA(+FP)] ─events+data─> [SimWorld: timing + data]
          hart 0 = compute CSRs, gauges    <──queries───   TCDM data, DMA, streamers, accelerator
          hart 1 = DMA                                     AccelEngine, stepped per cycle
                  └─── scheduler: the hart with the smaller cycle runs, 2-hart barrier ───┘
```

- **Front end** (`interp.cpp`, `sched.cpp`): a functional dual-hart RV32IMA(+FP) interpreter. It boots the ELF from
  its entry point, so the allocators return the same addresses as in the RTL simulation. It passes on the xDMA
  opcodes, the SNAX CSRs, the hardware barrier and `mcycle`; `tohost`/`fromhost` carry `printf` and the exit code.
- **Co-simulation**: the program paces itself by polling the model (`SIMBACORE_BUSY`, the gauges,
  `snrt_dma_wait_all`). The scheduler always steps the hart with the smaller cycle, and a poll spins until the model
  changes state, so every poll ends at the right simulated cycle. The barrier moves both harts to the later cycle.
- **Timing world** (`world.cpp`): decodes the streamer CSRs and `MODE` at START, configures the engine and steps it
  from `advance_to`. A DMA copies its data at once; its timing is tracked apart.

## The engine (`cyc_engine.{hpp,cpp}`)

One engine, `AccelEngine`, steps every mode of the SimbaCore on one 32-bank `Fabric`, together with the DMA. No stage
has a closed-form duration: contention, DMA traffic hidden behind FIFO slack, overlap between stages and pipeline fill
and drain all follow from stepping.

### `MODE` selects the units

`configure()` decodes the enable bits and `switchCoreMode` of `SimbaCoreCtrlBundle` (`SimbaCoreMode.scala`). The
enabled ports do not tell which units run, because the modes share ports. The bit positions are copied by hand into
`cyc_engine.cpp` and `world.cpp`, and the CSR numbers into `snax_csr.hpp`; they have to follow a change of the hardware.

| `kind_` | Launch | Units and ports |
| --- | --- | --- |
| 1 | with the SUC (Phase 2 and its partial modes) | osCore: R0, R1 → W0. SUC: R7 (`dt_BC`), R10 (`z`) → W2. isCore: R11 (`y`), R12, R13 → W3. switchCore: R2, R3, R5, alongside the SUC |
| 2 | both GEMM cores without the SUC | `PHASE1`: osCore (R0, R1) → convolution (R3, R4) → isCore (R12, R13 → W3), streamed on-chip. `IS_OSGEMM`: the cores run independently, the osCore writes through W0 and the isCore reads through R11 |
| 3 | osCore only | R0, R1 → W0 |
| 4 | isCore only | the array runs at full rate, only the drain through W3 is stepped |
| 5 | SIMD, no core enabled | every enabled reader and writer |

A SIMD launch takes wall-clock time but adds nothing to the performance counter: the counter belongs to the MambaCore,
and the SIMD core sits outside it.

### One cycle

- Every active port proposes the addresses of its next lanes. The fabric picks one winner per bank, first by urgency (a
  reader about to run empty, a writer about to run full), then round-robin. A bank used by the DMA grants nobody.
- A read lands one cycle after its grant. The lanes of a reader do not wait for each other: each one issues ahead, up
  to the depth of the address and data FIFOs, and a beat can be consumed once all its lanes have landed.
- A writer retires a beat once all its lanes are granted.
- The cores pop inputs and push outputs, and stall on an empty input or a full output FIFO. The gauges count the tiles
  and elements that retire.

An innermost stride-0 dimension of a reader replays the last beat. An outer one reads TCDM again, as in the RTL.

In a launch with the SUC:

- The SUC starts when the R10 gauge reaches the start count of the app, or when the program releases it through
  `SNAX_DELAYED_START_R10`. The isCore starts in the same way on R11.
- The dt projection of the switchCore streams into the scan and paces it.
- The isCore loads a tile of `y` serially while its array is idle, and then reuses it for `dFinal` steps.
- With [state carry](../../../../docs/dataflow/13_suc_carry.md), R13 and W3 move the state in proportion to the
  progress of the scan.

## Ideal cycle counts

These conflict-free counts are the `ideal` of the timeline, the totals of the gauges and, for the dt projection, the
pace of the switchCore. `dInner` is that of the tile.

```
M_i = seqLen / 16        K_i = dInner / 24

osCore       M_i · K_i · dModel
isCore       M_i · K_i · dFinal           dFinal = xProjDim in Phase 1, dModel in Phase 2
convolution  seqLen · dInner / 4
dt proj.     seqLen · dInner · dtRank / (4 · dtRankUnroll)
SUC          seqLen · dInner

R10 gauge  M_i · K_i      R11 gauge  seqLen · dInner      ISCORE_TILE_CNT  M_i · dFinal
```

## The bank conflict of `BC`

[memory_layouts/05 §5.5](../../../../../chisel-ssm/docs/memory_layouts/05_xproj_format.md#55-bc-bank-conflict-padding-padmatrices)
explains why the `BC` read conflicts with itself. In the model its cost is a result of the arbitration, not a factor:

- The SUC needs four R7 groups (`B` and `C`) every `delaySU` iterations, so one group per output.
- The four lanes of R7 issue on their own. While a blocked lane retries, the others read ahead, and because the next
  refresh lies on other banks, those reads overlap the end of the current one. The conflict therefore costs less than
  the factor of two that the number of banks suggests.

`test/suc_grid_test.cpp` checks the resulting factor with and without padding, for several tile sizes.

The [bank swizzle](../../../../docs/dataflow/22_agu_xor_swizzle.md) is applied to every address before its bank is
decoded.

## DMA (`DmaEngine`)

The DMA is stepped on the same clock and the same fabric as the streamers. It moves one beat of 64 B per cycle. A beat
takes the 8 banks of one superbank, on which `mem_wide_narrow_mux` gives the DMA priority over the streamers. A transfer
takes part from the cycle in which the program submits it.

`dma_submit` also tracks when a chain of transfers completes. The first transfer of a chain pays a first-beat latency,
the next ones follow without a gap.

## CSR writes

Streamer configuration that is written while the accelerator is busy costs nothing extra
([CSR preloading](../../../../docs/dataflow/08_performance_optimization.md#1-csr-preloading-during-busy-wait)). `MODE`,
the shape CSRs, START and everything written while the accelerator is idle pay the offload latency.

## Constants

The constants are derived from the RTL. Only the DMA latencies are read from a trace, with `calib/calibrate_dma.py`.

| Constant | File | Derivation |
| --- | --- | --- |
| streamer FIFO depths | `cyc.hpp` | copy of `fifo_depth` in `cfg/snax_simbacore_cluster.hjson` |
| `SNAX_CSR_WRITE_COST` | `snax_csr.hpp` | a `csrw` with `rd = x0` does not wait on the scoreboard, the offload spill register accepts in the same cycle and `req_ready` of the `ReqRspManager` is combinational |
| `LOAD_USE_STALL` | `snax_csr.hpp` | `register_core_req` + TCDM latency + `register_core_rsp`, paid by the instruction that uses the result |
| `MUL_STALL` | `snax_csr.hpp` | `register_offload_req` + multiplier stage + `register_offload_rsp` |
| `DIV_STALL` | `snax_csr.hpp` | worst case of the serial divider; the real count depends on the operands |
| `HW_BARRIER_RELEASE_COST` | `snax_csr.hpp` | arrival latch (`snitch_barrier.sv`) + release of `csr_stall` (`snitch.sv`) |
| `dma_first_beat_l3_`, `dma_first_beat_tcdm_` | `world.hpp` | request path of the iDMA backend (`axi_dma_backend.sv`) and three front-end stages; for L3 also the latency of the simulated L3 and crossbar |

## Checks

The checks run by default, and the run fails if one of them does. The AGU audit covers every launch, the other checks
only the first launch with the SUC.

### AGU audit

Runs on every launch and needs only the addresses:

- **Bounds:** every streamer stays inside TCDM.
- **Producer and consumer:** a reader that reads a word of a writer in the same launch reads only words of that
  writer.
- **Partial sums:** R13 is exempt from that rule, because its partial sums may start in a
  [zero buffer](../../../../docs/dataflow/05_fft.md#techniques-of-the-tiled-apps) and a requantised result fills only
  [half of their space](../../../../../chisel-ssm/docs/memory_layouts/02_gemm_layouts.md#25-requant-and-transpose-of-the-is-core-output).
  In a launch with the isCore it must not read words of R11 or R12.
- **No alias:** a writer never writes a word twice. Stride-0 dimensions are left out, because they accumulate on
  purpose. W3 is skipped, because a CMul may write
  [stale beats](../../../../docs/dataflow/05_fft.md#techniques-of-the-tiled-apps) to words that it overwrites later.

An order that is wrong but visits every word once goes unnoticed. `MEMSIM_LAYOUT_FAULT=1` feeds the audit two broken
AGUs to show that it finds them.

### osCore GEMM

Runs on the first launch with the SUC, if the osCore takes part in it. R0 must read in `flattenA` order, W0 must write
contiguously, and R10 must read a buffer that W0 wrote in this launch or the previous one. An integer GEMM is written
to `z` and read back in ConvFormat, and a permuted gather of its input shows that a wrong layout changes the result.

### `BC` delivery

`cyc_suc_bist` sends the `BC` groups through the fabric and a FIFO. The SUC must receive all of them and never use a
group before it has landed. A second run with a latency that is one cycle too short must be caught.

### FP32 datapath

`MEMSIM_DATAPATH=1` recomputes the osCore, the SUC and the isCore of Phase 2 in FP32 and compares them with the
reference. The operands are gathered through the
[documented layouts](../../../../../chisel-ssm/docs/memory_layouts/README.md), so a wrong layout or a stale read shows
up as a large difference on many elements. A global scale is divided out first, and the tolerance covers the rounding
to FP8 and the lookup tables of the hardware. Tensors that Phase 1 produces are taken from the reference.

Only the un-tiled `main` can be compared: a launch of a tiled app computes only part of the reference.

## Safe-to-start sweep

On the first launch with the osCore and the SUC, the engine is run with different start counts for R10 and R11. It
counts the reads of words that their producer has not yet written, in the real order in which W0 and W2 write and R10
and R11 read. A binary search gives the smallest start counts without such a read, and the run prints them next to
those of the app. A start count of the app that is too small fails the run.

## Timeline

`--timeline <file>.csv` writes one row `engine,start,end,ideal` per active window of an engine (`OSCORE`, `ISCORE`,
`SUC`, `SWITCHCORE`, `DMA`). `ideal` is the [ideal cycle count](#ideal-cycle-counts) of that work, so
`ideal / (end - start)` is the utilisation. In a `TCDM` row, `ideal` is the number of word accesses. Two more files
appear next to it:

- `<file>.fifo.csv`: occupancy of every streamer FIFO per cycle
- `<file>.s2s.csv`: stale reads for each start count of the sweep

`plot_timeline.py` draws all three:

```bash
python3 sim/plot_timeline.py sw/apps/<app>/build/<app>.elf   # runs memsim, then plots
python3 sim/plot_timeline.py --csv <file>.csv
```

## Known gaps

- **Snitch time:** instruction-cache refills and other latencies that depend on the environment are not modelled, so
  the wall-clock time comes out too low.
- **SIMD launches:** every enabled port moves one beat per cycle, whatever the operation. The lower rate of division
  and square root is missing.
- **Second spatial stride:** the engine uses it only for R7 in the scan and for W3 when it saves the SUC state.
  Elsewhere the four lanes of these ports are taken as equally spaced.
- **R7 read-ahead:** the engine reads `BC` ahead by the depth of the address FIFO, half of what the RTL does.
- **State carry:** the part of the state traffic that is not hidden under the scan is missing, which matters for a
  small `L_tile`.
- **Shallow FIFOs:** with both GEMM cores and the DMA active, the model is too optimistic about FIFOs on R0, R1 and W0
  that are shallower than in the cluster config. Check such a configuration in the RTL simulation. An R7 FIFO of fewer
  than 4 entries cannot be simulated, because the model collects a refresh of four groups in it.
- **Remap index 3** of the swizzle is treated as the identity.
