#!/usr/bin/env python3

# Copyright 2025 KU Leuven.
# Not released under license. All rights reserved.
#
# Standalone L1 TCDM memory model for the `fft-tiled` app. Design: docs/dataflow/05_fft.md "fft-tiled".

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "../../main/data"))
from memory_model_base import (
    FP8, BF16, D_INNER_UNROLL, pad_to_unroll, align64,
    MemoryReport, run_model, TCDM_BYTES,
)

STACK_RESERVE = 12 * 1024  # core stacks + TLS at the top of the TCDM


def plan(params: dict) -> dict:
    """Buffer sizes and the layout mode (shared with datagen).

    direct: Phase B's K-tile 0 is the re half, written in place by the CMul (needs nb_tiles_B == 2).
    resident: the im half also stays in TCDM, clear of the partition-2 psum (no L3 round trip).
    """
    L, dModel, L1, L2 = params["seqLen"], params["dModel"], params["L1"], params["L2"]
    nb_A = params["nb_tiles"]
    nb_B = params.get("nb_tiles_B", nb_A)
    L1p, L2p = pad_to_unroll(L1, D_INNER_UNROLL), pad_to_unroll(L2, D_INNER_UNROLL)
    len_p1_out = 2 * L * dModel * BF16 // 8 // nb_A
    len_had_reord = 2 * L * dModel * FP8 // 8
    p = {
        "weight1": 2 * L1 * L1p * FP8 // 8,
        "weight2": 2 * L2 * 2 * L2p * FP8 // 8,
        "twiddles": 2 * L * FP8 // 8,
        "in_tile": L * dModel * FP8 // 8 // nb_A,
        # psum (only when partition 1 spans several K-steps) + FP8 output in two quarters
        "p1_slot": (len_p1_out if L1p > D_INNER_UNROLL else 0) + len_p1_out // 2 + 64,
        "had_reord_tile": len_had_reord // nb_A,
        "half": len_had_reord // 2,
        "ktile": len_had_reord // nb_B,
        "p2_out": 2 * L * dModel * BF16 // 8,
    }
    p["always"] = align64(p["weight1"]) + align64(p["weight2"]) + align64(p["twiddles"]) + 64
    scratch = 2 * align64(p["in_tile"]) + align64(p["p1_slot"])
    budget = TCDM_BYTES - STACK_RESERVE
    half, ktile, p2 = align64(p["half"]), align64(p["ktile"]), align64(p["p2_out"])
    peak_resident = p["always"] + 2 * half + max(p2, scratch)
    peak_direct = p["always"] + half + max(p2, scratch + half)
    p["phase_a_fallback"] = scratch + 2 * align64(p["had_reord_tile"])
    peak_fallback = p["always"] + max(p["phase_a_fallback"], ktile + p2)
    can_direct = nb_B == 2 and params.get("direct", 1)
    p["resident"] = int(can_direct and peak_resident <= budget)
    p["direct"] = int(can_direct and (p["resident"] or peak_direct <= max(budget, peak_fallback)))
    p["scratch"] = scratch
    p["peak"] = peak_resident if p["resident"] else peak_direct if p["direct"] else peak_fallback
    return p


def build_report(params: dict) -> MemoryReport:
    p = plan(params)
    nb_A = params["nb_tiles"]
    report = MemoryReport("fft-tiled", {
        "seqLen": params["seqLen"], "dModel": params["dModel"], "L1": params["L1"], "L2": params["L2"],
        "nb_tiles_A": nb_A, "nb_tiles_B": params.get("nb_tiles_B", nb_A),
        "direct": p["direct"], "resident": p["resident"],
    })
    report.add_section("Always-live (TCDM resident)", [
        ("weight1", p["weight1"]), ("weight2", p["weight2"]), ("twiddles", p["twiddles"]),
        ("zero (K-step-0 psum source)", 64),
    ])
    report.add_section("Phase A scratch", [
        ("in_tile (x2)", 2 * align64(p["in_tile"])),
        ("partition1 slot", p["p1_slot"]),
        ("had_reord_a_tile (x2, fallback only)", 0 if p["direct"] else 2 * align64(p["had_reord_tile"])),
    ])
    report.add_section("hadamard_reordered", [
        ("K-tile slot (direct: the re half)", p["ktile"]),
        ("im half (direct; under the psum unless resident)", p["half"] if p["direct"] else 0),
    ])
    report.add_section("Phase B", [("partition2_out", p["p2_out"])])
    report.add_section("L3 staging (not counted in TCDM)",
                       [("hadamard_reordered (L3)", 0 if p["resident"] else 2 * p["half"])])
    report.add_peak("TCDM peak", p["peak"])
    return report


if __name__ == "__main__":
    run_model(build_report, os.path.dirname(os.path.abspath(__file__)))
