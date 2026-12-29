# 12. SUC async: several async rings on the isolated SUC

> [All dataflow pages](README.md)

`suc-async` runs the stand-alone SUC kernel (`M27_SUC_ONLY`), dInner-tiled, with **four** operands
in [async rings](09_async_tiling.md) instead of full-`seqLen` buffers: the `BC` input, the `x` and `z`
inputs, and the `y` output. `dt` stays resident for the full `seqLen` and is the only buffer that
grows with it. The weights, the bias, `A` and `D` are tile-sized.

## One loop, one gauge, four operands

All rings are serviced by the single DM core from one refill loop (`suc_ring_loop`), paced by
one gauge — `R11_DELAY_GAUGE`, the SUC output count. Number the slot visits `r = 0, 1, …` with
`r = (subtile r/nb_l_tiles, L-tile r%nb_l_tiles)`. Per visit the DM core does four transfers:

- **gather `x`** for the future visit `r + nb_slots`,
- **gather `z`** for the future visit `r + nb_slots`,
- **spill `y`** for the just-finished visit `r` (to its ConvFormat slot in L3),
- **refill `BC`** for the future visit.

`x`/`z` are per-dInner-tile, so their future gather is guarded by `r + nb_slots < visits`; `y` is
fully spilled to L3, so there is no separate post-loop spill stage. The first `nb_slots` slots of
every ring are preloaded before the SUC is started. The start is non-blocking, so the loop meets the
[sequencing requirement](09_async_tiling.md#critical-sequencing-requirement).

Four transfers per visit leave less slack than one, so the
[lead margin](09_async_tiling.md#sizing-the-ring-lead-margin) is tighter: a given tile size needs more
slots here than with a `BC` ring alone.

## Two slot granularities on the same schedule

The visit count (`nb_l_tiles · broadcast`) and gauge step (`L_tile · delaySU`) are shared by all
four rings, but the slots are **not** the same shape:

- **`BC` — full-L-tile slot.** The SUC re-reads `BC` identically across the
  `broadcast = dInner_tile / delaySU` channel-group passes, so a slot holds a whole L-tile and the
  refill only ever cycles L-tiles (idempotent across the broadcast passes).

- **`x`/`z`/`y` — compact per-subtile slot.** In ConvFormat the `convUnroll`-column subtile sits
  **outer** to the L sweep, so each subtile-pass touches **distinct** columns (unlike `BC`, which is
  re-read). So each `(L-tile, subtile)` is its own compact slot of `win_per_l_tile` subtile-windows
  (`xzy_l3_offset` maps a visit to its L3 chunk: col-block-major `(col-block, subtile)` decomposition
  plus the L-tile stride).

## TCDM layout

One sequentially-64B-aligned chain, all live during the per-dInner-tile compute loop (so the peak
is their sum):

```
dt (full seqLen) → BC ring (nb_slots) → dt_w1 → dt_w2 → dt_bias → A → D
    → x ring (nb_slots) → z ring (nb_slots) → y ring (nb_slots)
```
