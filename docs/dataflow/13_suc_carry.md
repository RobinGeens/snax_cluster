# 13. SUC carry: sequence-tiled SUC with state carry

> [All dataflow pages](README.md)

`suc-carry` runs the stand-alone SUC over a long `seqLen` as `nb_l_tiles` plain launches of one L-tile
each. The SSM hidden state is handed from one launch to the next, so every launch resumes where the
previous one stopped.

Like [suc-async](12_suc_async.md) its footprint does not grow with `seqLen`, here including `dt`. It
also moves less data: a `BC` L-tile is loaded from L3 once and re-read in TCDM for all channel groups,
while the async ring reloads it `dInner/delaySU` times.

## State carry through the IS-core streamer ports

The SUC has an input and an output for the hidden state, one vector of `dState` values per channel. The
IS-core is idle in the SUC-only modes, so its `in_c` (R13) and `out_d` (W3) ports move the state from
and to a buffer in TCDM. Two bits of the mode word control this:

- `sw_sucStateLoad` (bit 1): the state comes from R13. Without it, the state starts at zero.
- `sw_sucStateSave` (bit 0): the final state goes to W3. Without it, the final state is dropped.

| Mode | Load | Save | L-tile |
| --- | :---: | :---: | --- |
| `M34_SUC_ONLY_STATE_SAVE` | | x | first |
| `M35_SUC_ONLY_STATE_CARRY` | x | x | in between |
| `M36_SUC_ONLY_STATE_LOAD` | x | | last |

A state vector is `dState·accType` bits and takes `dState·accType / serialWidthD` beats. The state
buffer holds the vectors of all channels in channel order. R13 leads W3 by one channel group, so a
vector is read before it is overwritten and one buffer is enough. A port that is not needed (R13 on
the first tile, W3 on the last) is switched off with a zero temporal bound.

## Dataflow

A launch runs the full `dInner` over one L-tile.

- **`BC`** is re-read `dInner/delaySU` times by a stride-0 outer loop of R7.
- **`x`, `z`, `y`** are ConvFormat tiles, `[col-block][window][subtile]`. A col-block is contiguous in
  L3 and in TCDM, so a tile moves with one 2-D DMA of `dInner/dInnerUnroll` bursts. The streamers read
  and write it in SUCFormat order (col-block, subtile within it, window). A DMA gather in SUCFormat
  order would take `dInner/delaySU` small strided transfers per tile instead.
- **`dt`** and `BC` are interleaved per window in L3 and are gathered into separate slots.

`dt`, `BC`, `x`, `z` and `y` have two slots each. While a tile computes, the DM core gathers the next
tile and spills the `y` of the previous one, as in the
[three-stage pipeline](08_performance_optimization.md#41-three-stage-pipelined-loop).

The per-tile streamer bounds are the `M2_*_tb_sync`/`_ts_sync` arrays and the state bounds the
`M2_*_state_*` arrays of `data.h`.

## TCDM layout

One 64 B-aligned chain, with the `BC` slots on 2 KiB boundaries for the
[bank swizzle](22_agu_xor_swizzle.md):

```
dt_w1 → dt_w2 → dt_bias → A → D → state
   → dt[0] → BC[0] → x[0] → z[0] → y[0] → dt[1] → BC[1] → x[1] → z[1] → y[1]
```
