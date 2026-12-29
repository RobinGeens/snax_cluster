# 22. AGU XOR bank swizzle

> [All dataflow pages](README.md)

An address remap in every streamer AGU, selectable at runtime, that decorrelates TCDM bank
conflicts between concurrently sweeping streamer ports without costing memory.

## Hardware

Each reader and writer AGU has an `ADDR_REMAP_INDEX_<PORT>` CSR (generated
`streamer_csr_addr_map.h`):

| Index | Map | Note |
| :---: | --- | --- |
| `0` | identity | reset value |
| `1` | `addr[7:5] ^= addr[10:8]` | the swizzle |
| `2` | `addr[6:5] ^= addr[9:8]` | leaves bit 7 alone, so it swizzles within a half of 16 banks |
| `3` | `addr[7:5] ^=` XOR-fold of all bits above bit 7 | also separates addresses that are multiples of 2 KiB apart; no app uses it |

TCDM is word-interleaved with `bank = addr[7:3]` (32 banks x 8 B). The swizzle rotates
the 32 B four-bank group within each 256 B TCDM row by the row index (bits [10:8],
period 2 KiB). Bits [4:0] are untouched, so `bank % 4` is preserved and every access granularity
of the sparse interconnect (at most 4) stays legal.

The entries `0`, `-1` and `-2` of `tcdm_logic_word_size` in the cluster hjson
(`snax_simbacore_cluster.hjson`) select the mapping functions in
`hw/chisel/src/main/scala/snax/readerWriter/AddressGenUnit.scala`.

## Why it removes bank conflicts

Without the swizzle, equally aligned streams (e.g. all buffers 256 B-aligned, each
port sweeping +4 banks/cycle) hit the same bank group in every cycle. Shifting the buffers by some
banks does not help, because the total demand stays the same. A
[bank partition](20_double_gemm_conflict_free.md) does help, but it fixes the layout.

With the swizzle, the bank group a port hits also depends on the 256 B row it is in. Streams of the
same rate whose bases differ in `bits[10:8]` (their **phase**) sweep disjoint bank groups while in
lockstep; there are 8 phases. Streams of different rates drift through each other's phases and
collide in one of 8 cycles on average, whatever their phases are.

## Software recipe

The swizzle moves data only within each aligned 256 B row, and applying it twice gives the identity.
The DMA does not go through the AGU, so data that is loaded by DMA must be swizzled beforehand.

1. Give every concurrently live stream its own phase: place its buffer at byte
   offset `phase * 256 (mod 2048)` from a 2 KiB-aligned TCDM base. Ping-pong halves
   share their stream's phase. Buffer sizes and bases must be multiples of 256 B.
2. Pre-swizzle each DMA image in datagen with the same map, per DMA destination:
   the byte at buffer offset `o` goes to offset `swz(base + o) - base` (32 B chunks move
   as a unit). A plain 1-D DMA then lands every element at its swizzled address.
   Tiled tensors are swizzled tile by tile against the ping-pong destination bases.
3. Write `ADDR_REMAP_INDEX_<PORT> = 1` for every port that touches swizzled buffers,
   after `set_streamer_csr`. The value persists across launches.
4. Result checks: outputs sit at swizzled addresses. Sample checks read the result at
   the swizzled index and the reference at the logical index (datagen emits both arrays,
   `M<id>_test_samples_<T>` and `..._swz`).

**Keep a psum pair (R13/W3) identity-mapped.** W3 trails R13 on the same buffer by a few rows. With the
swizzle these rows have different keys, and the pair sometimes collides with itself, which it never does
under the identity map.

## The `BC` read of the SUC (`bc_swizzle`)

The four words of an R7 beat lie on two pairs of
[aliased banks](../../../chisel-ssm/docs/memory_layouts/05_xproj_format.md#55-bc-bank-conflict-padding-padmatrices).
Under the swizzle they always land in four different bank groups, because they span consecutive rows
and the keys of nearby rows never differ by exactly 4. The conflict is gone without the padding.
`bc_swizzle: 1` in the params selects this, `bc_pad_banks` the padding, and an app uses at most one of
them.

- **Apps that produce `dt_BC` in Phase 1** write it through the swizzle: W3 and R13 are swizzled in Phase 1,
  and the bias image is pre-swizzled. Phase 2 reads it through R2 and R7 and sets R13/W3, by then its own
  psum pair, back to the identity. The Phase 1 psum pair is the exception to the rule above: its few
  conflicts weigh less than those of the SUC.
- **Apps that load `BC` from L3** (`suc-carry`, `p2-carry`) swizzle R7 only. `dt` and `BC` have slots of
  their own, the `BC` slots sit on 2 KiB boundaries, and datagen pre-swizzles the `BC` windows of the L3
  image for them.

## Where it is used

| App | Swizzled ports |
| --- | --- |
| `is-osgemm-tiled` | all but the psum pair: R0, R1, R11, R12, W0 |
| `main`, `main-tiled`, `main-tiled-unfused`, `main-tiled-oscore` | `dt_BC`: R13/W3 in Phase 1, R2/R7 in Phase 2 |
| `vmamba-tiled` | the same, but its params select the padding |
| `suc-carry` | `BC`: R7 |
| `p2-carry` | `BC`: R7, with index 2 when [`bank_split`](15_p2_carry.md#bank-split-bank_split) confines `BC` to a half |

## Limits

- **Only a saturated port loses cycles to an alias.** The reorder streams of the FFT apps hit the same
  bank twice in a beat, but the CMul consumes data at half the peak rate of these ports, so a swizzle
  has nothing to gain there.
- **Do not add it to a skip-128 partition by default.** The streams within a half are mostly free of
  conflicts by layout, and the swizzle replaces that by occasional collisions. It pays off for a stream that
  conflicts with itself, such as `BC` in `p2-carry`.
- **Release margins depend on the `BC` conflict.** Without the conflict the SUC catches up with the
  osCore sooner. In an app where `z` is produced in the same launch, a safe-to-start margin tuned with the
  conflict releases R10 too early, and `y` then has scattered zeros. `main-tiled-oscore` therefore widens
  its margin when `bc_swizzle` is set.
