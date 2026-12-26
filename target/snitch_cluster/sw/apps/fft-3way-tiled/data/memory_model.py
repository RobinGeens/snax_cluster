#!/usr/bin/env python3

# Copyright 2025 KU Leuven.
# Not released under license. All rights reserved.
#
# Standalone L1 TCDM memory model and layout for the `fft-3way-tiled` app (offsets are shared with
# datagen). Design: docs/dataflow/05_fft.md "fft-3way-tiled".

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "../../main/data"))
from memory_model_base import (  # type: ignore[import]
    FP8,
    BF16,
    SEQ_LEN_UNROLL,
    D_INNER_UNROLL,
    TCDM_BYTES,
    align64,
    MemoryReport,
    run_model,
)


def _padded(x: int) -> int:
    # Lx_padded = Lx*dInnerUnroll/seqLenUnroll (per-16-tile pad), uniform for L1/L2/L3.
    assert (x * D_INNER_UNROLL) % SEQ_LEN_UNROLL == 0, f"L axis {x} must be even"
    return x * D_INNER_UNROLL // SEQ_LEN_UNROLL


DELTA = 32  # bank offset between the re and im quarters of a gemm1/gemm2 output
H_GAP = 96  # gap between the re and im regions of the full H2
STALE_BEATS = 5  # zero beats a truncated requantising launch leaves in W3 (FIFO 4 + output skid 1)
PAD = 192  # dead bytes below a buffer whose writer absorbs the stale beats
STACK_RESERVE = 12 * 1024  # core stacks + TLS at the top of the TCDM


def plan(params: dict) -> dict:
    """Buffer sizes, TCDM offsets and the zero-buffer size decision (shared with datagen)."""
    L = params["seqLen"]
    dModel = params["dModel"]
    L1, L2, L3 = params["L1"], params["L2"], params["L3"]
    nb_d = params["nb_tiles_A"]
    l3_tile = params.get("l3_tile", L3)

    assert L1 * L2 * L3 == L, f"L1*L2*L3 ({L1*L2*L3}) must equal seqLen ({L})"
    assert dModel % nb_d == 0, f"dModel ({dModel}) must be divisible by nb_tiles_A ({nb_d})"
    assert L3 % l3_tile == 0, f"L3 ({L3}) must be divisible by l3_tile ({l3_tile})"
    dM = dModel // nb_d
    L3t = l3_tile
    Lt = L1 * L2 * L3t
    nb_l3 = L3 // l3_tile
    L1p, L2p, L3p = _padded(L1), _padded(L2), _padded(L3)
    K_1 = L1p // D_INNER_UNROLL
    K_1t = K_1 // ((K_1 + 1) // 2)
    K_3t = 2 * L3p // D_INNER_UNROLL // nb_l3
    q_stride = Lt * dM * FP8 // 8 + DELTA

    p = {
        "dM": dM,
        "nb_l3": nb_l3,
        "q_stride": q_stride,
        "stale_beats": STALE_BEATS,
        "h_gap": H_GAP,
        "weight1": 2 * L1 * L1p * FP8 // 8,
        "weight2": 2 * L2 * 2 * L2p * FP8 // 8,
        "weight3": 2 * L3 * 2 * L3p * FP8 // 8,
        "in_tile": Lt * dM * FP8 // 8,
        "tw1_tile": 2 * Lt * FP8 // 8,
        "tw2_tile": 2 * L2 * L3t * FP8 // 8,
        "psum_tile": 4 * q_stride,                            # gemm1/2 psum (4 quarters)
        "out_tile": 2 * q_stride,                             # gemm1/2 FP8 output (re, im quarters)
        "hsize_tile": 2 * Lt * dM * FP8 // 8,                 # cmul1 output (H2c)
        "full_h2": 2 * L * dM * FP8 // 8 + H_GAP,
        "slot_size": align64(2 * L * dM * BF16 // 8),         # full partition-3 psum
    }
    p["p3_out"] = p["slot_size"] // 2
    p["weights"] = align64(p["weight1"]) + align64(p["weight2"]) + align64(p["weight3"])
    # With one l3-tile nothing is prefetched into `in` before gemm2 ends, so H2c overlays it.
    h2c_on_in = nb_l3 == 1
    in_region = max(p["in_tile"], p["hsize_tile"]) if h2c_on_in else p["in_tile"]

    def layout(zero_bytes: int, hidden: bool) -> dict:
        o = {"p3_hidden": int(hidden), "zero_bytes": zero_bytes}
        o["off_h2"] = p["weights"] + PAD
        o["off_zero"] = o["off_h2"] + align64(p["full_h2"])
        o["off_in"] = o["off_zero"] + align64(zero_bytes) + PAD
        o["off_tw1"] = o["off_in"] + align64(in_region)
        o["off_tw2"] = o["off_tw1"] + align64(p["tw1_tile"])
        o["off_p"] = o["off_tw2"] + align64(p["tw2_tile"])
        out_end = o["off_p"] + align64(p["psum_tile"] + p["out_tile"])
        if h2c_on_in:
            o["off_h2c"] = o["off_in"]
            scratch_end = out_end
            # gemm1 writes its output behind the psum only when it spans 2 K-steps.
            p3_out_min = out_end if K_1t > 1 else align64(o["off_p"] + p["psum_tile"])
        else:
            o["off_h2c"] = out_end + PAD
            scratch_end = p3_out_min = o["off_h2c"] + align64(p["hsize_tile"])
        if hidden:
            # The partition-3 output stays clear of everything written before barrier A of the
            # next slice (its scatter runs there); the psum in front of it overlays the dead
            # P/H2c scratch but not in/tw (gathered behind partition 3).
            o["off_p3_out"] = max(o["off_p"] + (K_3t - 1) * p["slot_size"], p3_out_min)
            o["off_p3"] = o["off_p3_out"] - (K_3t - 1) * p["slot_size"]
            o["peak"] = o["off_p3_out"] + (p["slot_size"] if K_3t == 1 else p["p3_out"])
        else:
            # Compact: the psum overlays all the scratch and the zero-padded output lands in place.
            o["off_p3"] = o["off_p3_out"] = o["off_in"]
            o["peak"] = max(scratch_end, o["off_in"] + p["slot_size"])
        return o

    # The zero buffer feeds every accumulation's first psum read: sized for the full partition-3
    # psum when that fits, else for the per-tile gemm psums only. Hidden layout first.
    budget = TCDM_BYTES - STACK_RESERVE
    big, small = max(p["slot_size"], align64(p["psum_tile"])), align64(p["psum_tile"])
    options = [layout(big, True), layout(small, True), layout(big, False), layout(small, False)]
    p.update(next((o for o in options if o["peak"] <= budget), options[-1]))
    p["in_region"] = in_region
    return p


def build_report(params: dict) -> MemoryReport:
    p = plan(params)
    report = MemoryReport(
        "fft-3way-tiled",
        {
            "seqLen": params["seqLen"], "dModel": params["dModel"],
            "L1": params["L1"], "L2": params["L2"], "L3": params["L3"],
            "nb_tiles_A": params["nb_tiles_A"], "dM": p["dM"],
            "l3_tile": params.get("l3_tile", params["L3"]), "nb_l3": p["nb_l3"],
        },
    )
    report.add_section(
        "Weights (full, resident)",
        [("weight1", p["weight1"]), ("weight2", p["weight2"]), ("weight3", p["weight3"])],
    )
    report.add_section(
        "Resident across phases",
        [("H2_full (partition-3 input)", p["full_h2"]), ("ZERO (K-step-0 psum source)", p["zero_bytes"])],
    )
    report.add_section(
        "Stages 1-4 tile-local scratch",
        [
            ("in_tile (gathered; H2c overlays it when nb_l3 == 1)", p["in_region"]),
            ("tw1_tile (gathered)", p["tw1_tile"]),
            ("tw2_tile (gathered)", p["tw2_tile"]),
            ("P_tile (gemm1/2 psum)", p["psum_tile"]),
            ("F_tile (gemm1/2 FP8 output)", p["out_tile"]),
            ("H2_tile (cmul1 out)", 0 if p["off_h2c"] == p["off_in"] else p["hsize_tile"]),
        ],
    )
    report.add_section(
        "Partition 3 (psum overlays stages 1-4 scratch)",
        [("P3 (full BF16 psum)", p["slot_size"]), ("P3 FP8 output (hidden layout)", p["p3_out"] if p["p3_hidden"] else 0)],
    )
    report.add_section(
        "L3 staging (not counted in TCDM)",
        [("partition3_out (L3)", 2 * params["seqLen"] * params["dModel"] * BF16 // 8)],
    )
    report.add_peak("TCDM peak", p["peak"])
    return report


if __name__ == "__main__":
    run_model(build_report, os.path.dirname(os.path.abspath(__file__)))
