# main-tiled-oscore: open points

The app is described in [Async tiling](../../../../../docs/dataflow/09_async_tiling.md).

- Phase 2 can hang at a later dInner tile: the R11 gauge stops advancing.
- The results are not confirmed at production sizes. `iscore_out_P1` and `iscore_out_P2` are resident in full, so
  check the TCDM budget first.
- The ring is not confirmed for many refills per launch (`nb_l_tiles` > 8). `osgemm-tiled-async` hung there.
