# Batch-weighted streamer-FIFO depth sweep

Produces `../fifo_sweep_summary_batch_pareto.txt`: the cost-vs-weighted-batch-latency
Pareto front over per-port FIFO depths (cost = Σ depth × channels), plus always-included
reference rows (current config, the recommendation, salvage variants).
Evaluator is memsim with the `MEMSIM_STREAMER_DEPTHS` override; deltas are taken on the
SimbaCore counter and overlaid on the vsim wall-clock baselines from `report.json`. A row weighs
`mult · n_layer · model_mix`, from `weights.json`.

## Files

Tracked:
- `sweep_lib.py` — cached parallel memsim evaluator + weighted objective.
- `sweep_driver.py` — `oat` (per-port ±1 screen), `greedy` (frontier), `refine` (swaps).
- `build_rows.py` — regenerates `rows.json`/`weights.json` from `batch_run_config.hjson`,
  `report.json` and the excel weight table in its `MULT_NL` dict.
- `make_report.py` — scores every vector in `points.json` (+ any new `*_trace.json`) and
  writes the summary.
- `points.json` — the evaluated depth vectors (the only non-regenerable data).

Gitignored working data: `rows.json`/`weights.json` (from `build_rows.py`),
`eval_cache.json` (memsim results, keyed on the memsim binary hash — missing entries
re-run automatically, no license needed), `oat.json` (caching-speedup usage map).

## Re-score, e.g. with different weights

```bash
python3 build_rows.py     # after editing MULT_NL, or on a fresh checkout
python3 make_report.py
```

## Caveats

- Rows marked `model-optimistic` make R0, R1 or W0 shallower than the current config, and R7 cannot be
  evaluated below 4 entries: see the [known gaps of memsim](../../target/snitch_cluster/sim/docs/memsim.md#known-gaps).
  Check such a config in vsim before adopting it.
- Rerun the [safe-to-start sweep](../../target/snitch_cluster/sim/docs/memsim.md#safe-to-start-sweep) for the config
  that is adopted.
