#!/usr/bin/env python3

# Copyright 2025 KU Leuven.
# Not released under license. All rights reserved.
#
# Author: Robin Geens <robin.geens@kuleuven.be>
#
# Tiled 2-way partitioned FFT. See docs/dataflow/05_fft.md "fft-tiled".

import pathlib
import sys
import os
import hjson

sys.path.append(os.path.join(os.path.dirname(__file__), "../../../../../../util/sim/"))
# Path in Occamy
sys.path.append(os.path.join(os.path.dirname(__file__), "../../../../../../../util/sim/"))
sys.path.append(os.path.join(os.path.dirname(__file__), "../../main/data"))
sys.path.append(str(pathlib.Path(__file__).resolve().parent))

from datagen_base import DataGeneratorBase, FP8, BF16, BANK_BYTES  # type: ignore[import]
from datagen_cli import main as datagen_cli_main  # type: ignore[import]


class DataGenerator(DataGeneratorBase):
    APP_NAME = "fft-tiled"

    def __init__(self, **kwargs):
        super().__init__(self.APP_NAME, **kwargs)
        local_params_path = self.params_in_path(__file__)
        with local_params_path.open() as f:
            local_params = hjson.loads(f.read())
        for key, value in local_params.items():
            self.kwargs.setdefault(key, value)

    def run(self):
        self.build_data()
        self._run_memory_model()

    @staticmethod
    def _memory_model():
        import importlib.util
        app_dir = os.path.dirname(os.path.abspath(__file__))
        spec = importlib.util.spec_from_file_location("memory_model", os.path.join(app_dir, "memory_model.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, app_dir

    def _run_memory_model(self):
        mod, app_dir = self._memory_model()
        from memory_model_base import run_model_from_datagen
        comment = run_model_from_datagen(mod.build_report, app_dir)
        self.lines_params.append(comment)

    def build_data(self):
        mode_id = 6
        assert f"M{mode_id}_ISGEMM_SQ" in self.kwargs, f"verify mode_id {mode_id} for ISGEMM_SQ"
        seqLenUnroll = self.kwargs["seqLenUnroll"]
        dInnerUnroll = self.kwargs["dInnerUnroll"]
        iscore_serial_width = self.kwargs["iscore_serial_width"]
        suc_serial_width_BC = self.kwargs["suc_serial_width_BC"]
        dModel = self.kwargs["dModel"]
        L = self.kwargs["seqLen"]
        L1 = self.kwargs["L1"]
        L2 = self.kwargs["L2"]
        L1_padded = self.kwargs["L1_padded"]
        L2_padded = self.kwargs["L2_padded"]
        nb_tiles = self.kwargs["nb_tiles"]
        nb_tiles_B = self.kwargs.get("nb_tiles_B", nb_tiles)

        # Phase A has nb_tiles dModel tiles, Phase B has nb_tiles_B K-tiles
        assert L2 % nb_tiles == 0, f"L2 ({L2}) must be divisible by nb_tiles ({nb_tiles})"
        assert dModel % nb_tiles == 0, f"dModel ({dModel}) must be divisible by nb_tiles ({nb_tiles})"
        L2_tile = L2 // nb_tiles
        dModel_tile = dModel // nb_tiles

        M_1 = (2 * L1) // seqLenUnroll
        M_2 = (2 * L2) // seqLenUnroll
        K_1 = L1_padded // dInnerUnroll
        K_2 = 2 * L2_padded // dInnerUnroll
        assert K_2 % nb_tiles_B == 0, f"K_2 ({K_2}) must be divisible by nb_tiles_B ({nb_tiles_B})"
        K_2_t = K_2 // nb_tiles_B  # K-steps in the K-tile slot
        N_1 = dModel * L2
        N_2 = dModel * L1
        N_1_tile = dModel * L2_tile  # N of a Phase A tile

        assert L1 % seqLenUnroll == 0
        assert L1 * L2 == L
        assert L1_padded // dInnerUnroll == L1 // seqLenUnroll
        assert (2 * suc_serial_width_BC) // 8 == 4 * BANK_BYTES

        b_in_width = self.kwargs["gemm_weight_width"]
        b_array_width = seqLenUnroll * FP8
        b_downsize_factor = b_in_width / b_array_width
        downsized_N_2 = int(N_2 / b_downsize_factor)
        downsized_N_1_tile = int(N_1_tile / b_downsize_factor)
        assert downsized_N_1_tile == N_1_tile / b_downsize_factor

        cd_array_width = seqLenUnroll * BF16
        assert cd_array_width == b_in_width

        # ---- Streamer bounds (one K-step per launch) ----
        # Partition 1 requantises into re/im quarters p1_q_stride apart
        psum_p1_tile = ([M_1 * N_1_tile, 1], [cd_array_width // 8, 0])
        p1_q_stride = L * dModel_tile * FP8 // 8 + 32
        assert M_1 * N_1_tile * cd_array_width // 8 // 4 == L * dModel_tile * FP8 // 8
        psum_p2_head = ([M_2 * N_2, 1], [cd_array_width // 8, 0])
        weight2_kmacro_bytes = (2 * L2 * 2 * L2_padded * FP8 // 8) // K_2
        had_reord_kmacro_bytes = downsized_N_2 * b_in_width // 8
        # Phase A spill: one chunk per k2-group
        nk_2 = L2 // seqLenUnroll
        spill_chunk = dModel_tile * L1 * seqLenUnroll * FP8 // 8
        spill_l3_kstride = dModel * L1 * seqLenUnroll * FP8 // 8

        plan = self._memory_model()[0].plan(self.kwargs)
        direct = plan["direct"]

        streamers = {
            #
            # Step 1: partition 1 (Phase A)
            #
            "R11_1": (  # iscore A: one K-step of weight1
                [2 * L1 * L1_padded * FP8 // iscore_serial_width // K_1],
                [iscore_serial_width // 8],
            ),
            "R12_1": (  # iscore B: one K-step of the input tile
                [downsized_N_1_tile, M_1, 1],
                [
                    b_in_width // 8,
                    0,
                    downsized_N_1_tile * b_in_width // 8,
                ],
            ),
            "R13_1": psum_p1_tile,
            "W3_1": psum_p1_tile,
            "W3_1F": ([M_1 * N_1_tile // 4, 2], [cd_array_width // 8, p1_q_stride]),
            #
            # Step 2: hadamard with fused re/im reorder (Phase A)
            #
            "R7_2": (  # SIMD A: partition 1 output
                [
                    L2 // seqLenUnroll,  # l2-high: 16-wide l2 groups beyond the spatial vector
                    seqLenUnroll,  # l1_dft within a macro-row
                    L1 // seqLenUnroll,  # M-tile (macro-row) of l1_dft
                    dModel_tile,  # d
                ],
                [
                    2 * seqLenUnroll * BANK_BYTES,  # l2-high: skip the 2 spatial[0] matrices
                    BANK_BYTES,  # l1_dft within a macro-row
                    seqLenUnroll * N_1_tile * FP8 // 8,  # jump to next M-tile
                    seqLenUnroll * L2 * FP8 // 8,  # next d
                ],
                [
                    # spatial[0]: next bank-transposed matrix
                    seqLenUnroll * BANK_BYTES,
                    p1_q_stride,  # spatial[1]: re/im split
                ],
            ),
            "R13_2": (  # SIMD B: twiddles, the same for every d
                [
                    2 * L * FP8 // (2 * suc_serial_width_BC),
                    dModel_tile,  # d
                ],
                [4 * BANK_BYTES, 0],
            ),
            "W3_2": (  # SIMD output, loops [k2-group, l1, M-tile, d]. The spatial loops split re and im.
                [nk_2, seqLenUnroll, L1 // seqLenUnroll, dModel_tile],
                # direct: k2-groups one K-step apart
                [spill_l3_kstride if direct else spill_chunk, seqLenUnroll, seqLenUnroll * seqLenUnroll,
                 L1 * seqLenUnroll],
                [BANK_BYTES, L * dModel_tile * FP8 // 8],
            ),
            #
            # Step 3: partition 2 (Phase B), one K-step per launch accumulating in place.
            #
            "R11_3H": ([(2 * L2 * 2 * L2_padded * FP8 // iscore_serial_width) // K_2], [iscore_serial_width // 8]),
            "R12_3H": ([downsized_N_2, M_2, 1], [b_in_width // 8, 0, downsized_N_2 * b_in_width // 8]),
            "R13_3H": psum_p2_head,
            "W3_3H": psum_p2_head,
            # Requantising launch, W3 bounded to the real output
            "W3_3F": ([M_2 * N_2 // 2, 1], [cd_array_width // 8, 0]),
        }

        # ---------- Buffer sizes ------------------------------------------------
        len_weight1 = 2 * L1 * L1_padded * FP8 // 8
        len_weight2 = 2 * L2 * 2 * L2_padded * FP8 // 8
        len_in = L * dModel * FP8 // 8
        len_twiddles = 2 * L * FP8 // 8
        len_partition1_out = 2 * L * dModel * BF16 // 8
        len_hadamard_out = 2 * L * dModel * FP8 // 8
        len_hadamard_reordered = 2 * L * dModel * FP8 // 8
        len_partition2_out = 2 * L * dModel * BF16 // 8

        for name, value in (
            ("in", len_in),
            ("partition1_out", len_partition1_out),
            ("hadamard_out", len_hadamard_out),
            ("hadamard_reordered", len_hadamard_reordered),
            ("partition2_out", len_partition2_out),
            ("twiddles", len_twiddles),
        ):
            assert value % nb_tiles == 0, f"length_{name} ({value}) not divisible by nb_tiles ({nb_tiles})"

        # Phase A tiles
        len_in_tile = len_in // nb_tiles
        len_partition1_out_tile = len_partition1_out // nb_tiles
        len_hadamard_reordered_tile = len_hadamard_reordered // nb_tiles  # tile total (re + im)
        len_hadamard_reordered_tile_re = len_hadamard_reordered_tile // 2  # re half
        # Phase B K-tiles
        len_weight2_ktile = len_weight2 // nb_tiles_B
        len_hadamard_reordered_ktile = len_hadamard_reordered // nb_tiles_B

        len_twiddles_per_tile_padded = len_twiddles
        len_twiddles_tiled_total = len_twiddles  # shared by all tiles

        specs = [
            ("weight1", len_weight1),
            ("weight2", len_weight2),
            ("in", len_in),
            ("partition1_out", len_partition1_out),
            ("twiddles", len_twiddles),
            ("hadamard_out", len_hadamard_out),
            ("hadamard_reordered", len_hadamard_reordered),
            ("partition2_out", len_partition2_out),
        ]
        lengths, deltas = self._collect_lengths_and_deltas(specs)

        assert plan["p1_slot"] == (len_partition1_out_tile if K_1 > 1 else 0) + 2 * p1_q_stride
        tile_scalars = {
            "dModel_tile": dModel_tile,
            "N_1_tile": N_1_tile,
            "K_1": K_1,
            "weight1_kmacro_bytes": (2 * L1 * L1_padded * FP8 // 8) // K_1,
            "in_kmacro_bytes": downsized_N_1_tile * b_in_width // 8,
            # partition-1 slot: [psum (only when K_1 > 1) | re quarter | im quarter]
            "p1_out_off": len_partition1_out_tile if K_1 > 1 else 0,
            "p1_slot_bytes": plan["p1_slot"],
            "direct": direct,
            "resident": plan["resident"],
            "K_2": K_2,
            "stale_beats": 5,
            "length_in_tile": len_in_tile,
            "length_partition1_out_tile": len_partition1_out_tile,
            "length_hadamard_reordered_tile": len_hadamard_reordered_tile,
            "length_hadamard_reordered_tile_re": len_hadamard_reordered_tile_re,
            # ---- twiddles ----
            "length_twiddles_per_tile_padded": len_twiddles_per_tile_padded,
            "length_twiddles_tiled_total": len_twiddles_tiled_total,
            # ---- Phase A spill (per k2-group chunk) ----
            "nk_2": nk_2,
            "spill_chunk": spill_chunk,
            "spill_l3_kstride": spill_l3_kstride,
            # ---- Phase B K-tiles ----
            "K_2_t": K_2_t,
            "weight2_kmacro_bytes": weight2_kmacro_bytes,
            "had_reord_kmacro_bytes": had_reord_kmacro_bytes,
            "length_weight2_ktile": len_weight2_ktile,
            "length_hadamard_reordered_ktile": len_hadamard_reordered_ktile,
            "nb_tiles_B": nb_tiles_B,
        }
        scalars = {**lengths, **deltas, **tile_scalars}

        test_data = {
            **{
                name: "uint8_t"
                for name in (
                    "dft_weight1",
                    "dft_weight2",
                    "dft_in",
                    "partition1_expected",
                    "twiddles",
                    "hadamard_expected",
                    "hadamard_reordered",
                    "partition2_expected",
                )
            }
        }
        tests = {"expected": 2 * L * dModel}

        self.build_mode(mode_id, streamers, scalars=scalars, test_data=test_data, tests=tests)


if __name__ == "__main__":
    datagen_cli_main(DataGenerator)
