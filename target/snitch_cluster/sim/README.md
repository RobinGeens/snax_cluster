# memsim

Functional and cycle-accurate simulator of the memory transfers of the SNAX cluster with the SimbaCore accelerator.
It runs a compiled app `.elf` on the host, without podman or a license, and is orders of magnitude faster than the
RTL simulation.

How the model works, what it checks and where it is less accurate: [`docs/memsim.md`](docs/memsim.md).

## Build and run

From `target/snitch_cluster`:

```bash
make -C sim                                                 # host g++ (C++17)
./bin/snitch_cluster.memsim sw/apps/<app>/build/<app>.elf   # drop-in for ./bin/snitch_cluster.vsim
```

| Flag | Effect |
| --- | --- |
| `--timing-only` | skip the layout checks |
| `--timeline <file>.csv` | write the [activity of every engine](docs/memsim.md#timeline) |

The program prints its cycle counts as in the RTL simulation, so `scripts/batch_run_report.py` reads both logs the
same way. Its own result check cannot pass, because the model does not compute in BF16 and FP8, so those lines are
suppressed. The last lines give the verdict of the model, see [Checks](docs/memsim.md#checks).

## Environment variables

| Variable | Effect |
| --- | --- |
| `MEMSIM_DEBUG` | summary of the run |
| `MEMSIM_ACC` | durations of every accelerator launch |
| `MEMSIM_DMA` | the first DMA transfers |
| `MEMSIM_ENGDBG` | layout, gauge and DMA trace of the engine |
| `MEMSIM_BANKHIST` | contention per bank and per port |
| `MEMSIM_L3_BYTES` | bytes the DMA reads from and writes to L3. Reads of zeros that the program never wrote (zero inits) are listed apart |
| `MEMSIM_TCDM_BYTES` | bytes every streamer port moves in TCDM, per set of enabled cores (osCore, suCore, isCore; `000` is SIMD), and the TCDM side of the DMA. Counted from the streamer configuration, not from the timing model. A reader with an innermost stride of 0 reads once and replays. Ports with a zero outer bound never start and are listed as `idle config` |
| `MEMSIM_SHOW_APP_CHECK` | print the app's own result check |
| `MEMSIM_DATAPATH` | compare an [FP32 datapath](docs/memsim.md#fp32-datapath) with the reference (un-tiled `main` only) |
| `MEMSIM_LAYOUT_FAULT` | self-test of the AGU audit |
| `MEMSIM_STREAMER_DEPTHS` | 18 comma-separated FIFO depths (R0..R13, W0..W3) that replace those of the cluster config |
| `MEMSIM_DMA_PERIOD` | cycles per beat of the [DMA](docs/memsim.md#dma-dmaengine) from and to L3, 1 by default. With 0 it keeps that speed, but the DMA takes no banks from the streamers |

## Calibrate the DMA constants

```bash
python3 sim/calib/calibrate_dma.py logs/trace_chip_00_dma_00001.log
```

## Files

- `src/`: `main`, `interp` (RV32IMA+FP), `sched` (dual-hart co-simulation), `world` (timing, data and checks), `cyc`
  (TCDM fabric, streamers, DMA), `cyc_engine` (accelerator), `mem`, `elf`, `machine`, `hart`, `snax_csr`, `fp`
- `test/`: stand-alone tests of the `BC` bank conflict (`suc_grid_test`) and of the verdict of the AGU audit
  (`layout_verdict_test`); their headers have the build commands
- `calib/`: DMA calibration script and its `constants.json`
- `plot_timeline.py`: plots a timeline
- `tune_s2s.py`: writes the safe-to-start boundary of the model into the parameters of an app
