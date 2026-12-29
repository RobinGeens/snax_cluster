# 7. VMamba SS2D: `vmamba`, `vmamba-tiled`

> [All dataflow pages](README.md)

> The SS2D maths, the scan directions and the generated files:
> [chisel-ssm/docs/vmamba_dataflow.md](../../../chisel-ssm/docs/vmamba_dataflow.md).
> The two Mamba phases, their tensors and the buffers they share: [4. Mamba main](04_mamba_main.md).

SS2D runs the Mamba block along K = 4 scan directions over an `H × W` grid
(`seqLen = H·W`), sums the four results and normalises the sum:

```
Per direction k (4 times):
  Phase 1 (PHASE1)            → conv_out (= x), iscore_out (= dt, B, C)
  Phase 2 (PHASE2)            → z, y_k, iscore_out_k
Cross-merge (3 × SIMD_ADD_FP8)  y_merged = Σ_k y_k, each in the original token order
RMSNorm (7 SIMD launches)       y_norm
```

## `vmamba`

Each direction runs Phase 1 and Phase 2 of `main`. Only two operands differ per direction and are
loaded at its start: the scanned input `oscore_in` and the x_proj weight `iscore_weight` of Phase 1.
The other weights are shared and stay resident.

**Cross-scan and cross-merge.** The generator writes the four scanned inputs (`oscore_in_K`) and the
four SUC outputs with the scan undone (`y_invperm_K`). The program loads them from L3, so no core
permutes data. The merge therefore adds the reference outputs, not the `y_k` the program computed.

**Output projection.** `out_proj` runs inside Phase 2, on each direction by itself.

**RMSNorm.** The five launches of the [RMSNorm chain](03_simd_kernels.md#rmsnorm), with a launch in
front that widens the FP8 sum to BF16 (`SIMD_NOOP_FP8_REQUANT`) and one behind that narrows the
result to FP8 (`SIMD_NOOP_BF16_REQUANT`). The streamers read the
[layout](../../../chisel-ssm/docs/memory_layouts/10_simd.md#104-inprod--rms--reduction-across-tiles) of
`rmsnorm`, which equals the channel-major layout of the merge only for `seqLen` = 16.

**Verification.** The program checks `y_merged` and `y_norm`. The `z`, `y_k` and `out_proj` results of
the four directions are not compared with the reference. The merge rounds to FP8 after every
addition, and the reference does the same.

The program embeds the inputs and x_proj weights of all four directions, so L3 bounds its size
before the TCDM does.

## `vmamba-tiled`

The same pipeline with both phases dInner-tiled as in [`main-tiled`](04_mamba_main.md#main-tiled), but
without the skew of Phase 2: all cores work on the same tile in a launch, and the readers of `z` (R10)
and `y` (R11) start on the safe-to-start gauges. The RMSNorm walks the channel-major layout, so `seqLen`
can be larger than 16. Only `y_norm` is checked.
