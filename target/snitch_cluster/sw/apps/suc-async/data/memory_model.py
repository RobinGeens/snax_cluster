#!/usr/bin/env python3

# Copyright 2025 KU Leuven.
# Not released under license. All rights reserved.
#
# Standalone L1 TCDM memory model for the `suc-async` app. See docs/dataflow/12_suc_async.md.

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "../../main/data"))
from memory_model_base import (
    FP8,
    BANK_BYTES,
    SEQ_LEN_UNROLL,
    CONV_UNROLL,
    derive_mamba_params,
    MemoryReport,
    sequential_bytes,
    run_model,
)


def build_report(params: dict) -> MemoryReport:
    L = params["seqLen"]
    dModel = params["dModel"]
    nb = params["nb_tiles"]
    nb_l_tiles = params["nb_l_tiles"]
    nb_slots = params["nb_slots"]
    derived = derive_mamba_params(params)
    dInner = derived["dInner"]
    dtRank = derived["dtRank"]
    dConv = derived["dConv"]
    dState = derived["dState"]
    dtRankUnroll = 6

    report = MemoryReport(
        "suc-async",
        {
            "seqLen": L,
            "dModel": dModel,
            "dInner": dInner,
            "nb_tiles": nb,
            "nb_l_tiles": nb_l_tiles,
            "nb_slots": nb_slots,
        },
    )

    L_tile = L // nb_l_tiles

    # Full dt and the BC ring, both bank-padded
    bc_matrix_bytes = SEQ_LEN_UNROLL * BANK_BYTES
    bc_matrix_stride = bc_matrix_bytes + params.get("bc_pad_banks", 0) * BANK_BYTES
    pad_win = lambda raw: (raw // bc_matrix_bytes) * bc_matrix_stride
    len_dt_packed = pad_win(L * dtRank * FP8 // 8)
    len_bc_l_tile = pad_win(L_tile * (2 * dState) * FP8 // 8)
    len_bc_ring = nb_slots * len_bc_l_tile

    # One tile of the weights, the bias, A and D
    len_dt_w1 = (dInner * (dtRank // dtRankUnroll) * dConv * FP8 // 8) // nb
    len_dt_w2 = (dInner * (dtRank // dtRankUnroll) * (dtRankUnroll - dConv) * FP8 // 8) // nb
    len_dt_bias = (dInner * FP8 // 8) // nb
    len_A = (dInner * dState * FP8 // 8) // nb
    len_D = (dInner * FP8 // 8) // nb

    # x, z and y rings. A slot holds one subtile of an L-tile.
    subtile_bytes = SEQ_LEN_UNROLL * CONV_UNROLL * FP8 // 8
    win_per_l_tile = (L // nb_l_tiles) // SEQ_LEN_UNROLL
    len_xzy_ring = nb_slots * win_per_l_tile * subtile_bytes

    # In the pointer order of src/main.c
    live_bufs = [
        ("dt PACKED (full)", len_dt_packed),
        (f"BC ring ({nb_slots}x{len_bc_l_tile}B)", len_bc_ring),
        ("dt_weight_1", len_dt_w1),
        ("dt_weight_2", len_dt_w2),
        ("dt_bias", len_dt_bias),
        ("A", len_A),
        ("D", len_D),
        (f"x ring ({nb_slots} slots)", len_xzy_ring),
        (f"z ring ({nb_slots} slots)", len_xzy_ring),
        (f"y ring ({nb_slots} slots)", len_xzy_ring),
    ]
    report.add_section("Resident during compute (×1 each)", live_bufs)

    report.add_section("L3 staging (not counted in TCDM)", [("y (L3, full)", L * dInner * FP8 // 8)])

    report.add_peak("SUC compute (all buffers live)", sequential_bytes([s for _, s in live_bufs]))
    return report


if __name__ == "__main__":
    run_model(build_report, os.path.dirname(os.path.abspath(__file__)))
