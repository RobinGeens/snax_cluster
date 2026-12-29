#!/usr/bin/env python3

# Copyright 2025 KU Leuven.
# Not released under license. All rights reserved.
#
# Author: Robin Geens <robin.geens@kuleuven.be>
#
# Datagen for einfft-double-conflictfree, on the golden data of einfft-tiled-is-osgemm.
# See docs/dataflow/20_double_gemm_conflict_free.md.

import pathlib
import sys
import os
import hjson

sys.path.append(os.path.join(os.path.dirname(__file__), "../../../../../../util/sim/"))
sys.path.append(os.path.join(os.path.dirname(__file__), "../../../../../../../util/sim/"))
sys.path.append(os.path.join(os.path.dirname(__file__), "../../main/data"))
sys.path.append(str(pathlib.Path(__file__).resolve().parent))

from datagen_base import DataGeneratorBase, FP8, BF16, BANK_BYTES  # type: ignore[import]
from datagen_cli import main as datagen_cli_main  # type: ignore[import]


# Half of a 256 B block. The low halves lie in banks 0-15, the high halves in banks 16-31.
SKIP_BLOCK = 128


def skip128(bounds, strides, block=SKIP_BLOCK):
    """Rewrite a streamer (temporal bounds and byte strides, dim 0 = contiguous beat sweep) for the skip layout:
    dim 0 is split into `block` B pieces on 256 B centres and every outer stride is scaled by 256 / block.
    Drop trailing dims of bound 1 before the call, the AGU has 4 dims."""
    s0 = strides[0]
    assert block % s0 == 0, f"beat stride {s0} must divide {block}"
    inner = block // s0  # beats per block
    assert bounds[0] % inner == 0, f"dim0 bound {bounds[0]} not divisible by {inner}"
    blocks = bounds[0] // inner
    new_bounds = [inner, blocks]
    new_strides = [s0, 2 * SKIP_BLOCK]
    for b, s in zip(bounds[1:], strides[1:]):
        assert s % block == 0 or s == 0, f"outer stride {s} must be a multiple of {block}"
        new_bounds.append(b)
        new_strides.append(2 * SKIP_BLOCK // block * s)
    assert len(new_bounds) <= 4, f"skip-128 needs {len(new_bounds)} loop dims (max 4)"
    return new_bounds, new_strides


class DataGenerator(DataGeneratorBase):
    # Uses the generated data of einfft-tiled-is-osgemm
    APP_NAME = "einfft-tiled-is-osgemm"
    NB_BRANCHES = 4
    TCDM_BYTES = 512 * 1024

    def __init__(self, **kwargs):
        super().__init__(self.APP_NAME, **kwargs)
        local_params_path = self.params_in_path(__file__)
        with local_params_path.open() as f:
            local_params = hjson.loads(f.read())
        for key, value in local_params.items():
            self.kwargs.setdefault(key, value)

    def run(self):
        self.build_einfft_data()
        self._run_memory_model()

    def _run_memory_model(self):
        import importlib.util

        app_dir = os.path.dirname(os.path.abspath(__file__))
        spec = importlib.util.spec_from_file_location("memory_model", os.path.join(app_dir, "memory_model.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        from memory_model_base import run_model_from_datagen

        comment = run_model_from_datagen(mod.build_report, app_dir)
        self.lines_params.append(comment)

    # ------------------------------------------------------------------
    # Bias expansion helpers.
    # ------------------------------------------------------------------
    def _semi_expand_bias_conv(self, bias_flat, nBranches, dPerB, seqLen, Mu, Nu, conv_unroll):
        """Bias of the real side, expanded in ConvFormat order."""
        repeat = 16 // conv_unroll
        groups_per_d3 = Nu // conv_unroll
        n_d3 = dPerB // Nu
        l2_count = seqLen // Mu
        assert len(bias_flat) == nBranches * dPerB
        out = []
        for branch in range(nBranches):
            bb = bias_flat[branch * dPerB : (branch + 1) * dPerB]
            for d3 in range(n_d3):
                for _ in range(l2_count):
                    for d2 in range(groups_per_d3):
                        g = d3 * groups_per_d3 + d2
                        group = bb[g * conv_unroll : (g + 1) * conv_unroll]
                        out.extend(group * repeat)
        expected = nBranches * n_d3 * l2_count * groups_per_d3 * 16
        assert len(out) == expected, f"{len(out)} != {expected}"
        return out

    def build_einfft_data(self):
        mode_id = 3  # reuse the OSGEMM (M3_) prefix for all buffers/scalars
        assert f"M{mode_id}_OSGEMM" in self.kwargs
        assert "M4_ISGEMM" in self.kwargs and "M5_ISGEMM_NO_REQUANT" in self.kwargs
        Mu = self.kwargs["seqLenUnroll"]
        Nu = self.kwargs["dInnerUnroll"]
        conv_unroll = self.kwargs["convUnroll"]
        seqLen = self.kwargs["seqLen"]
        dModel = self.kwargs["dModel"]
        oscore_serial_width = self.kwargs["oscore_serial_width"]
        iscore_serial_width = self.kwargs["iscore_serial_width"]
        nBranches = self.NB_BRANCHES

        assert dModel % nBranches == 0
        dPerB = dModel // nBranches
        assert dPerB % Nu == 0, f"dPerB ({dPerB}) must be a multiple of dInnerUnroll ({Nu})"
        assert (
            seqLen >= 2 * Mu
        ), f"seqLen ({seqLen}) must be >= 2*seqLenUnroll ({2 * Mu}); M=1 breaks the folded imag narrow."

        iosgemm_no_requant = self.kwargs["M32_IS_OSGEMM_NO_REQUANT"]
        noop_bf16_requant_relu = self.kwargs["M41_SIMD_NOOP_BF16_REQUANT_RELU"]

        # ============================ OS-core (real side) =====================
        a_in_width = Mu * FP8
        b_in_width = self.kwargs["gemm_weight_width"]
        b_array_width = Nu * FP8
        d_array_width = Mu * Nu * FP8
        assert d_array_width % oscore_serial_width == 0
        b_downsize_factor = b_in_width / b_array_width

        M = seqLen // Mu
        K_os = dPerB
        N_os = dPerB // Nu  # N tiles of one matmul
        downsized_K = int(K_os / b_downsize_factor)
        assert downsized_K == K_os / b_downsize_factor
        len_x_branch = seqLen * dPerB * FP8 // 8
        # A weight tile that is no multiple of 128 B takes 64 B blocks.
        w_tile_bytes = downsized_K * b_in_width // 8
        w_block = SKIP_BLOCK if w_tile_bytes % SKIP_BLOCK == 0 else SKIP_BLOCK // 2
        assert w_tile_bytes % w_block == 0, f"weight tile {w_tile_bytes} B not a multiple of {w_block} B"

        # One launch computes [rr | ii]: the outermost R0 loop steps from x_re to x_im
        os_streamers = {
            "R0": skip128([K_os * M, N_os, 2], [a_in_width // 8, 0, len_x_branch]),
            "R1": skip128([downsized_K, M, 2 * N_os], [b_in_width // 8, 0, w_tile_bytes], w_block),
            "W0": skip128([(d_array_width // oscore_serial_width) * M * 2 * N_os], [oscore_serial_width // 8]),
        }

        # ============================ IS-core (imag side) =====================
        a_in_width_is = Mu * Nu * FP8
        assert a_in_width_is % iscore_serial_width == 0
        K_t = 2 * dPerB // Nu  # IS reduction over [x_re | x_im], unrolled over Nu
        downsized_dFinal = int(dPerB / b_downsize_factor)
        assert downsized_dFinal == dPerB / b_downsize_factor

        psum_bounds_and_strides = ([M * dPerB, K_t], [Mu * BF16 // 8, 0])
        is_streamers = {
            "R11": skip128([K_t * M * (a_in_width_is // iscore_serial_width)], [iscore_serial_width // 8]),
            "R12": skip128([downsized_dFinal, M, K_t], [b_in_width // 8, 0, w_tile_bytes], w_block),
            "R13": skip128(*psum_bounds_and_strides),
            "W3": skip128(*psum_bounds_and_strides),
        }

        # ============================ SIMD fuse (shared) ======================
        n_elems = seqLen * dPerB
        assert n_elems % 32 == 0
        n_fp8_cycles = n_elems // 32
        n_bf16_cycles = n_elems // 16

        # R13 walk over the bias of the real side
        groups_per_d3 = Nu // conv_unroll
        group_bytes = 16 * BF16 // 8
        l2_count = seqLen // Mu
        dim1_bound = l2_count * groups_per_d3
        r13_bias_tb = [Mu // (16 // conv_unroll), dim1_bound, N_os, 1]
        r13_bias_ts = [0, group_bytes, dim1_bound * group_bytes, 0]

        # R7_widen, R13_fp8_skip (rr, ii) and R7_bf16_skip (psum) walk skip-128 buffers
        r7_spatial = [BANK_BYTES, 2 * BANK_BYTES]
        r7_widen_skip_tb, r7_widen_skip_ts = skip128([n_fp8_cycles], [32])
        r13_fp8_skip_tb, r13_fp8_skip_ts = skip128([n_fp8_cycles], [32])
        r7_bf16_skip_tb, r7_bf16_skip_ts = skip128([n_bf16_cycles], [32])

        simd_streamers = {
            "R7_widen": (r7_widen_skip_tb, r7_widen_skip_ts, r7_spatial),
            "R13_fp8_skip": (r13_fp8_skip_tb, r13_fp8_skip_ts, [BANK_BYTES]),
            "W3_widen": ([n_bf16_cycles, 1, 1, 1], [32, 0, 0, 0], [BANK_BYTES]),
            "R7_bf16": ([n_bf16_cycles, 1, 1, 1], [32, 0, 0, 0], r7_spatial),
            "R7_bf16_skip": (r7_bf16_skip_tb, r7_bf16_skip_ts, r7_spatial),
            "R13_bias": (r13_bias_tb, r13_bias_ts, [BANK_BYTES]),
            "W3_fp8": ([n_fp8_cycles, 1, 1, 1], [32, 0, 0, 0], [BANK_BYTES]),
        }

        streamers = {**os_streamers, **is_streamers, **simd_streamers}

        # ============================ Buffer sizes ============================
        len_w_branch = dPerB * dPerB * FP8 // 8
        len_d = seqLen * dPerB * FP8 // 8  # OS scratch (rr/ii) ConvFormat FP8
        len_cd = seqLen * dPerB * BF16 // 8  # IS scratch (ri/ir) BF16
        len_bf16 = seqLen * dPerB * BF16 // 8  # SIMD staging
        len_out_branch = seqLen * dPerB * FP8 // 8
        len_bias_mini_branch = (dPerB // Nu) * l2_count * groups_per_d3 * 16 * BF16 // 8
        len_bias_im_branch = seqLen * dPerB * BF16 // 8  # full flattenCD bias

        for nm, ln in (("x_branch", len_x_branch), ("cd", len_cd)):
            assert ln % SKIP_BLOCK == 0, f"skip buffer {nm} length {ln} not a multiple of {SKIP_BLOCK}"

        len_x = nBranches * len_x_branch
        len_w = nBranches * len_w_branch
        len_out = nBranches * len_out_branch

        # ---- Biases -----------------------------------------------------------
        bias_names_re = ("bias_1_real", "bias_2_real")
        bias_re_mini = {}
        for name in bias_names_re:
            flat = self._read_data_int(f"M{mode_id}_{name}.bin")
            bias_re_mini[name] = self._semi_expand_bias_conv(flat, nBranches, dPerB, seqLen, Mu, Nu, conv_unroll)
        bias_im_full = {
            "bias_1_imag": self._read_data_int(f"M{mode_id}_bias_1_imag_bcast.bin"),
            "bias_2_imag": self._read_data_int(f"M{mode_id}_bias_2_imag_bcast.bin"),
        }

        # ---- Specs (DMA'd / verified tensors) --------------------------------
        specs = [
            ("x_real", len_x),
            ("x_imag", len_x),
            ("x_real_conv", len_x),
            ("x_imag_conv", len_x),
            ("x_2_real", len_x),
            ("x_2_imag", len_x),
            ("x_2_real_conv", len_x),
            ("x_2_imag_conv", len_x),
            ("weight_1_real", len_w),
            ("weight_1_imag", len_w),
            ("weight_2_real", len_w),
            ("weight_2_imag", len_w),
            ("weight_1_real_is", len_w),
            ("weight_1_imag_is", len_w),
            ("weight_2_real_is", len_w),
            ("weight_2_imag_is", len_w),
            ("output_1_real", len_out),
            ("output_1_imag", len_out),
            ("output_2_real", len_out),
            ("output_2_imag", len_out),
        ]
        lengths, deltas = self._collect_lengths_and_deltas(specs)

        scalars = {
            **lengths,
            **deltas,
            "nBranches": nBranches,
            "dPerB": dPerB,
            "length_x_branch": len_x_branch,
            "length_w_branch": len_w_branch,
            "w_block": w_block,
            "length_d": len_d,
            "length_cd": len_cd,
            "length_bf16": len_bf16,
            "length_out_branch": len_out_branch,
            "length_bias_mini_branch": len_bias_mini_branch,
            "length_bias_im_branch": len_bias_im_branch,
            "IS_OSGEMM_NO_REQUANT": iosgemm_no_requant,
            "SIMD_NOOP_BF16_REQUANT_RELU": noop_bf16_requant_relu,
            "SIMD_SUB_FP8_REQUANT": self.kwargs["M51_SIMD_SUB_FP8_REQUANT"],
            "SIMD_ADD_BF16_REQUANT": self.kwargs["M53_SIMD_ADD_BF16_REQUANT"],
            "SIMD_ADD_BF16_RELU_REQUANT": self.kwargs["M54_SIMD_ADD_BF16_RELU_REQUANT"],
        }

        test_data = {name: "uint8_t" for name, _ in specs}
        tests = {
            "output_1_real": nBranches * seqLen * dPerB,
            "output_1_imag": nBranches * seqLen * dPerB,
            "output_2_real": nBranches * seqLen * dPerB,
            "output_2_imag": nBranches * seqLen * dPerB,
        }

        self.build_mode(mode_id, streamers, scalars=scalars, test_data=test_data, tests=tests)
        # One activation chunk by default
        if "nb_chunks" not in self.kwargs:
            self.format("uint32_t", "nb_chunks", 1)

        for name in bias_names_re:
            self.format_vector("uint16_t", f"M{mode_id}_{name}_mini", bias_re_mini[name])
        for name in ("bias_1_imag", "bias_2_imag"):
            self.format_vector("uint16_t", f"M{mode_id}_{name}_full", bias_im_full[name])


if __name__ == "__main__":
    datagen_cli_main(DataGenerator)
