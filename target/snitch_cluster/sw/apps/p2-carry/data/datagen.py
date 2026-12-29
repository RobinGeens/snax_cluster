#!/usr/bin/env python3

# Copyright 2025 KU Leuven.
# Not released under license. All rights reserved.
#
# Data, TCDM map and streamer programs of the p2-carry app. See docs/dataflow/15_p2_carry.md.

import os
import sys
import importlib.util

import hjson

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(_HERE, "../../main/data"))

from datagen_base import BANK_BYTES, BANKWIDTH, BF16, NUM_LOOPS, DataGeneratorBase, FP8  # type: ignore[import]
from datagen_cli import main as datagen_cli_main  # type: ignore[import]

# Load suc-carry's generator by path, because this module has the same name
_spec = importlib.util.spec_from_file_location(
    "_suc_carry_datagen", os.path.abspath(os.path.join(_HERE, "../../suc-carry/data/datagen.py"))
)
assert _spec is not None and _spec.loader is not None
_suc_carry_datagen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_suc_carry_datagen)


TCDM_ROW = 256  # bytes: one word in each of the 32 banks
COLUMN = 64  # bytes: the part of a row in 8 neighbouring banks


class DataGenerator(_suc_carry_datagen.DataGenerator):
    APP_NAME = "p2-carry"
    CHANNEL_SLICES = True
    # Per bank_split value: the columns of the TCDM rows that hold a buffer, as (first, number). A buffer that is
    # not listed is contiguous.
    BANK_SPLITS = (
        {},
        dict(oscore_in=(0, 2), oscore_weight=(0, 2), dt=(0, 2), BC=(2, 2), state=(2, 2), A=(2, 2)),
        dict(oscore_in=(0, 1), oscore_weight=(1, 1), dt=(0, 2), BC=(2, 2), state=(2, 2), A=(2, 2), z=(2, 1)),
    )

    def __init__(self, **kwargs):
        DataGeneratorBase.__init__(self, self.APP_NAME, **kwargs)
        self.phase1_scalars = {}
        self.phase2_scalars = {}
        local = self.params_in_path(__file__)
        for key, value in hjson.loads(local.read_text()).items():
            self.kwargs.setdefault(key, value)
        self.columns = self.BANK_SPLITS[self.kwargs.get("bank_split", 0)]
        self.BC_ROW_BYTES = self._row_bytes("BC")

    def run(self):
        super().run()  # P2 tensors and self.lt_programs
        self._emit_p2_carry()

    def _row_bytes(self, buf):
        """Bytes of every TCDM row that `buf` occupies."""
        return self.columns.get(buf, (0, 4))[1] * COLUMN

    def _emit_tcdm_map(self, L_tile):
        """Emit the TCDM offsets of all buffers: one slot for those of a channel slice, two for those of a tile."""
        su = self.seqLenUnroll
        dI = self.dInner_tile
        slice_bufs = {
            buf: self.phase2_scalars[f"length_{buf}_tile"]
            for buf in ("dt_weight_1", "dt_weight_2", "dt_bias", "A", "D", "oscore_weight")
        }
        slice_bufs["state"] = dI * self.dState * BF16 // 8
        tile_bufs = {
            "oscore_in": L_tile * self.dModel * FP8 // 8,
            "dt": L_tile // su * self._pad_win(su * self.dtRank * FP8 // 8),
            "BC": L_tile // su * self._pad_win(su * 2 * self.dState * FP8 // 8),
            **{buf: L_tile * dI * FP8 // 8 for buf in ("x", "z", "y")},
        }
        size = {**slice_bufs, **tile_bufs}
        offsets = {buf: [] for buf in size}
        end = [0] * 4  # of each column
        # Two-column buffers first, then the one-column ones, then the contiguous ones.
        for buf in sorted([*size, *tile_bufs], key=lambda buf: (buf not in self.columns, -self._row_bytes(buf))):
            first, n = self.columns.get(buf, (0, 4))
            # 2 KiB-aligned for the swizzle
            align = 2048 if buf == "BC" else TCDM_ROW if buf in self.columns else 64
            start = -(-max(end[first : first + n]) // align) * align
            assert n == 4 or size[buf] % (n * COLUMN) == 0, f"{buf} does not fill whole rows"
            end[first : first + n] = [start + size[buf] * 4 // n] * n
            offsets[buf].append(start + first * COLUMN)
        # The two stacks and the core-local storage take the top 8 KiB.
        assert max(end) <= 503 * 1024, f"Phase A needs {max(end)} B of TCDM: raise nb_tiles or nb_l_tiles"
        for buf in size:
            self.lines_params.append(f"uint32_t M2_tcdm_{buf}[] = {{{', '.join(map(str, offsets[buf]))}}};")
            self.lines_params.append(f"uint32_t M2_row_{buf} = {self._row_bytes(buf)};")

    def _split(self, buf, tb, ts):
        """Rewrite the program of a contiguous buffer for the columns that hold `buf`."""
        row = self._row_bytes(buf)
        if row == TCDM_ROW:
            return tb, ts
        loops = []
        for n, s in zip(tb, ts):
            if s % row == 0:
                loops.append((n, s * TCDM_ROW // row))
            elif n * s <= row:
                loops.append((n, s))
            else:  # sweeps several rows
                assert row % s == 0 and n * s % row == 0, f"{buf}: {n} x {s} B does not split into {row} B rows"
                loops += [(row // s, s), (n * s // row, TCDM_ROW)]
        loops = [loop for loop in loops if loop[0] > 1]
        assert len(loops) <= NUM_LOOPS
        return [n for n, _ in loops], [s for _, s in loops]

    def _emit_streamer(self, name, tb, ts, buf=None):
        tb, ts = self._split(buf, tb, ts)
        tb = list(tb) + [1] * (NUM_LOOPS - len(tb))
        ts = list(ts) + [0] * (NUM_LOOPS - len(ts))
        self.lines_params.append(f"int32_t M2_{name}_tb[] = {{{', '.join(map(str, tb))}}};")
        self.lines_params.append(f"int32_t M2_{name}_ts[] = {{{', '.join(map(str, ts))}}};")

    def _emit_p2_carry(self):
        su = self.seqLenUnroll
        dI = self.dInner_tile
        nb_l_tiles = self.kwargs["nb_l_tiles"]
        L_tile = self.seqLen // nb_l_tiles
        assert self.seqLen % nb_l_tiles == 0 and L_tile % su == 0
        assert nb_l_tiles > 1 or self.nb_tiles == 1, "channel slices need at least two L-tiles"
        N_kern = dI // self.dInnerUnroll  # K-steps per launch (one channel slice)

        emit = self.lines_params.append

        # ---- SUC x (R9), z (R10) and y (W2): ConvFormat tiles in SUCFormat order ----
        conv_tb = [
            (self.convUnroll * su) // (BANKWIDTH // FP8),
            L_tile // su,
            self.dInnerUnroll // self.convUnroll,
            N_kern,
        ]
        conv_ts = [
            BANK_BYTES,
            su * self.dInnerUnroll * FP8 // 8,
            self.convUnroll * su * FP8 // 8,
            L_tile * self.dInnerUnroll * FP8 // 8,
        ]
        for name, buf in (("R9_lt", "x"), ("R10_lt", "z"), ("W2_lt", "y")):
            self._emit_streamer(name, conv_tb, conv_ts, buf)

        # ---- osCore in (R0), weight (R1) and out z (W0) ----
        self._emit_streamer(
            "R0_lt",
            [self.dModel, L_tile // su, N_kern],
            [su * FP8 // 8, self.dModel * su * FP8 // 8, 0],
            "oscore_in",
        )
        self._emit_streamer(
            "R1_lt",
            [self.downsized_dModel, L_tile // su, N_kern],
            [self.gemm_weight_width // 8, 0, self.downsized_dModel * self.gemm_weight_width // 8],
            "oscore_weight",
        )
        oscore_parallel_width_d = su * self.dInnerUnroll * FP8
        self._emit_streamer(
            "W0_lt",
            [(oscore_parallel_width_d // self.oscore_serial_width) * (L_tile // su) * N_kern],
            [self.oscore_serial_width // 8],
            "z",
        )

        # ---- switchCore in (R2), SUC A (R6), BC (R7) and state (R13 in, W3 out) ----
        self._emit_streamer("R2_lt", *self.lt_programs["R2"], "dt")
        self._emit_streamer("R6_lt", [dI * self.dState * FP8 // BANKWIDTH], [BANK_BYTES], "A")
        self._emit_streamer("R7_lt", *self.lt_programs["R7"], "BC")
        r7_ss = self.bc_matrix_stride * TCDM_ROW // self.BC_ROW_BYTES
        emit(f"int32_t M2_R7_lt_ss[] = {{{r7_ss}, {2 * r7_ss}}};")
        for name in ("R13_lt", "W3_lt"):
            self._emit_streamer(name, *self.lt_programs["state"], "state")

        assert not self.columns or self.bc_swizzle, "bank_split needs bc_swizzle"
        assert "z" not in self.columns or not self.kwargs.get("out_proj", 1), "a split z cannot be spilled"
        self._emit_tcdm_map(L_tile)

        # ---- output projection, K-tiled. Without it, a single K-tile keeps any dInner legal ----
        nb_op_k = self.kwargs.get("nb_op_k_tiles", 4) if self.kwargs.get("out_proj", 1) else 1
        assert self.dInner % (self.dInnerUnroll * nb_op_k) == 0, (
            "dInner must be a multiple of dInnerUnroll*nb_op_k_tiles"
        )
        op_dInner_tile = self.dInner // nb_op_k
        K_t = op_dInner_tile // self.dInnerUnroll
        a_in_width = su * self.dInnerUnroll * FP8
        self._emit_streamer(
            "R11_kt",
            [K_t * (self.seqLen // su) * (a_in_width // self.iscore_serial_width)],
            [self.iscore_serial_width // 8],
        )
        self._emit_streamer(
            "R12_kt",
            [self.downsized_dModel, self.seqLen // su, K_t],
            [self.gemm_weight_width // 8, 0, self.downsized_dModel * self.gemm_weight_width // 8],
        )
        self._emit_streamer("W3_kt", [(self.seqLen // su) * self.dModel, K_t], [su * BF16 // 8, 0])

        # ---- geometry of the ConvFormat tiles for the DMA ----
        colblock_count = dI // self.dInnerUnroll
        tcdm_colblock_stride = L_tile * self.dInnerUnroll * FP8 // 8  # one col-block of a tile
        l3_colblock_stride = self.seqLen * self.dInnerUnroll * FP8 // 8  # one col-block of the full tensor
        for name, val in [
            ("length_conv_l_tile", L_tile * dI * FP8 // 8),
            ("conv_colblock_count", colblock_count),
            ("conv_tcdm_colblock_stride", tcdm_colblock_stride),
            ("conv_l3_colblock_stride", l3_colblock_stride),
            ("conv_l_tile_l3_offset", tcdm_colblock_stride),  # of an L-tile within a col-block
            ("length_oscore_in_l_tile", L_tile * self.dModel * FP8 // 8),
            ("oscore_in_l_tile_offset", L_tile * self.dModel * FP8 // 8),
            # K-tiles of the output projection
            ("NB_OP_K_TILES", nb_op_k),
            ("op_dInner_tile", op_dInner_tile),
            ("length_op_a_tile", self.seqLen * op_dInner_tile * FP8 // 8),  # y K-tile bytes
            ("length_op_b_tile", op_dInner_tile * self.dModel * FP8 // 8),  # weight K-tile bytes
        ]:
            emit(f"uint32_t M2_{name} = {val};")


if __name__ == "__main__":
    datagen_cli_main(DataGenerator)
