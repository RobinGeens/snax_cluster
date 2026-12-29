// Copyright 2025 KU Leuven.
// Not released under license. All rights reserved.
//
// Author: Robin Geens <robin.geens@kuleuven.be>
//
// N-tiled EinFFT MLP on the OS-core with a SIMD fuse per tile. See docs/dataflow/06_einfft_mlp.md.

#include "data.h"
#include "snax-simbacore-lib.h"

#define _ALIGN64(p) ((uint8_t*)(((uintptr_t)(p) + 63u) & ~(uintptr_t)63u))

// Disable R13 and overwrite the zero strides of the bias walk: with stride 0 the AGU takes bound 0 as bound 1.
static inline void r13_safe_disable(void) {
    write_csr(S_STRIDE_BASE_READER_13, 1);
    write_csr(T_BOUND_BASE_READER_13 + 0, 0);
    write_csr(T_BOUND_BASE_READER_13 + 1, 0);
    write_csr(T_BOUND_BASE_READER_13 + 2, 0);
    write_csr(T_BOUND_BASE_READER_13 + 3, 0);
    write_csr(T_STRIDE_BASE_READER_13 + 0, 1);
    write_csr(T_STRIDE_BASE_READER_13 + 1, 1);
    write_csr(T_STRIDE_BASE_READER_13 + 2, 1);
    write_csr(T_STRIDE_BASE_READER_13 + 3, 1);
}

int main(void) {
    int err = 0;

    static uint8_t* l3_out_l1_re = NULL;
    static uint8_t* l3_out_l1_im = NULL;
    static uint8_t* l3_out_l2_re = NULL;
    static uint8_t* l3_out_l2_im = NULL;
    if (snrt_global_core_idx() == 0) {
        (void)snrt_l3alloc(16 * 1024);
        l3_out_l1_re = (uint8_t*)snrt_l3alloc(M3_length_output_1_real);
        l3_out_l1_im = (uint8_t*)snrt_l3alloc(M3_length_output_1_imag);
        l3_out_l2_re = (uint8_t*)snrt_l3alloc(M3_length_output_2_real);
        l3_out_l2_im = (uint8_t*)snrt_l3alloc(M3_length_output_2_imag);
    }
    snrt_cluster_hw_barrier();

    void* tcdm_base_ptr = snrt_l1_next();

    // ---- TCDM allocation ------------------------------------------------
    // x of one branch
    uint8_t* ptr_x_re_b = (uint8_t*)tcdm_base_ptr;
    uint8_t* ptr_x_im_b = _ALIGN64(ptr_x_re_b + M3_length_x_branch);

    // Expanded bias of one branch, double-buffered
    uint16_t* ptr_b_re_pp[2];
    uint16_t* ptr_b_im_pp[2];
    ptr_b_re_pp[0] = (uint16_t*)_ALIGN64(ptr_x_im_b + M3_length_x_branch);
    ptr_b_re_pp[1] = (uint16_t*)_ALIGN64((uint8_t*)ptr_b_re_pp[0] + M3_length_bias_mini_branch);
    ptr_b_im_pp[0] = (uint16_t*)_ALIGN64((uint8_t*)ptr_b_re_pp[1] + M3_length_bias_mini_branch);
    ptr_b_im_pp[1] = (uint16_t*)_ALIGN64((uint8_t*)ptr_b_im_pp[0] + M3_length_bias_mini_branch);

    // Output tile, double-buffered
    uint8_t* ptr_out_re_pp[2];
    uint8_t* ptr_out_im_pp[2];
    ptr_out_re_pp[0] = _ALIGN64((uint8_t*)ptr_b_im_pp[1] + M3_length_bias_mini_branch);
    ptr_out_im_pp[0] = _ALIGN64(ptr_out_re_pp[0] + M3_length_d_tile);
    ptr_out_re_pp[1] = _ALIGN64(ptr_out_im_pp[0] + M3_length_d_tile);
    ptr_out_im_pp[1] = _ALIGN64(ptr_out_re_pp[1] + M3_length_d_tile);

    uint8_t* p_after = _ALIGN64(ptr_out_im_pp[1] + M3_length_d_tile);

    // Bias as stored in L3, one row per d3 block
    uint8_t* ptr_b_re_cmp = p_after;
    uint8_t* ptr_b_im_cmp = _ALIGN64(ptr_b_re_cmp + M3_length_bias_cmp_branch);
    p_after               = _ALIGN64(ptr_b_im_cmp + M3_length_bias_cmp_branch);

    // Weight tile [W_re | W_im], double-buffered
    uint8_t* ptr_W_pp[2] = {p_after, _ALIGN64(p_after + M3_length_w_cat_tile)};
    p_after              = _ALIGN64(ptr_W_pp[1] + M3_length_w_cat_tile);

    // OS-core outputs: out_A = [rr | ri], out_B = [ir | ii]
    uint8_t* ptr_outA    = p_after;
    p_after              = _ALIGN64(p_after + M3_length_d_cat);
    uint8_t* ptr_outB    = p_after;
    p_after              = _ALIGN64(p_after + M3_length_d_cat);
    uint16_t* ptr_bf16_a = (uint16_t*)p_after;

    uint32_t simbacore_cycles = 0, start_cycles = 0;

    if (snrt_global_core_idx() == 0) {
        printf(
            "\nStarting program: einfft-tiled (per-tile fuse) "
            "(L=%u, dModel=%u, dPerB=%u, dPerB_tile=%u, nb_tiles=%u, nBranches=%u)\n\n",
            seqLen, dModel, M3_dPerB, M3_dPerB_tile, nb_tiles, M3_nBranches);
        printf("Expected L1 TCDM usage: %u B (%u KiB)\n", (uint32_t)L1_TCDM_PEAK_BYTES,
               (uint32_t)(L1_TCDM_PEAK_BYTES / 1024));
        init_cycle_counter();
        start_cycles = snrt_mcycle();
    }

    for (int layer = 0; layer < 2; layer++) {
        uint8_t* layer_x_re_l3   = (layer == 0) ? M3_x_real : M3_x_2_real;
        uint8_t* layer_x_im_l3   = (layer == 0) ? M3_x_imag : M3_x_2_imag;
        uint8_t* layer_w_re_l3   = (layer == 0) ? M3_weight_1_real : M3_weight_2_real;
        uint8_t* layer_w_im_l3   = (layer == 0) ? M3_weight_1_imag : M3_weight_2_imag;
        uint8_t* layer_b_re_l3   = (layer == 0) ? (uint8_t*)M3_bias_1_real_mini : (uint8_t*)M3_bias_2_real_mini;
        uint8_t* layer_b_im_l3   = (layer == 0) ? (uint8_t*)M3_bias_1_imag_mini : (uint8_t*)M3_bias_2_imag_mini;
        uint8_t* layer_out_re_l3 = (layer == 0) ? l3_out_l1_re : l3_out_l2_re;
        uint8_t* layer_out_im_l3 = (layer == 0) ? l3_out_l1_im : l3_out_l2_im;
        uint32_t add_bias_mode   = (layer == 0) ? M3_SIMD_ADD_BF16_RELU_REQUANT : M3_SIMD_ADD_BF16_REQUANT;

        for (uint32_t b = 0; b < M3_nBranches; b++) {
            int bbuf           = b & 1;
            uint8_t* w_re_b_l3 = layer_w_re_l3 + b * M3_length_w_branch;
            uint8_t* w_im_b_l3 = layer_w_im_l3 + b * M3_length_w_branch;

            // Iteration i: load weight tile i, compute tile i-1, spill tile i-2
            for (uint32_t i = 0; i < nb_tiles + 1; i++) {
                int buf = i & 1;

                if (snrt_is_dm_core()) {
                    if (i < nb_tiles) {
                        // Weight tile [W_re | W_im]
                        snrt_dma_start_1d(ptr_W_pp[buf], w_re_b_l3 + i * M3_length_w_branch_tile,
                                          M3_length_w_branch_tile);
                        snrt_dma_start_1d(ptr_W_pp[buf] + M3_length_w_branch_tile,
                                          w_im_b_l3 + i * M3_length_w_branch_tile, M3_length_w_branch_tile);
                    }

                    // x and bias of the branch
                    if (i == 0) {
                        snrt_dma_start_1d(ptr_x_re_b, layer_x_re_l3 + b * M3_length_x_branch, M3_length_x_branch);
                        snrt_dma_start_1d(ptr_x_im_b, layer_x_im_l3 + b * M3_length_x_branch, M3_length_x_branch);
                        snrt_dma_start_1d(ptr_b_re_cmp, layer_b_re_l3 + b * M3_length_bias_cmp_branch,
                                          M3_length_bias_cmp_branch);
                        snrt_dma_start_1d(ptr_b_im_cmp, layer_b_im_l3 + b * M3_length_bias_cmp_branch,
                                          M3_length_bias_cmp_branch);
                        // Repeat the bias row of each d3 block L/Mu times (TCDM to TCDM)
                        for (uint32_t d3 = 0; d3 < M3_length_bias_cmp_branch / M3_length_bias_row; d3++) {
                            uint32_t blk = d3 * M3_bias_rows_per_d3 * M3_length_bias_row;
                            snrt_dma_start_2d((uint8_t*)ptr_b_re_pp[bbuf] + blk, ptr_b_re_cmp + d3 * M3_length_bias_row,
                                              M3_length_bias_row, M3_length_bias_row, 0, M3_bias_rows_per_d3);
                            snrt_dma_start_2d((uint8_t*)ptr_b_im_pp[bbuf] + blk, ptr_b_im_cmp + d3 * M3_length_bias_row,
                                              M3_length_bias_row, M3_length_bias_row, 0, M3_bias_rows_per_d3);
                        }
                    }

                    // Spill output tile i-2
                    if (i >= 2) {
                        uint32_t st = i - 2;
                        int sbuf    = st & 1;
                        snrt_dma_start_1d(layer_out_re_l3 + b * M3_length_out_branch + st * M3_length_d_tile,
                                          ptr_out_re_pp[sbuf], M3_length_d_tile);
                        snrt_dma_start_1d(layer_out_im_l3 + b * M3_length_out_branch + st * M3_length_d_tile,
                                          ptr_out_im_pp[sbuf], M3_length_d_tile);
                    }
                    snrt_dma_wait_all();
                }

                if (i >= 1 && snrt_global_core_idx() == 0) {
                    uint32_t tile = i - 1;
                    int cbuf      = tile & 1;
                    int obuf      = tile & 1;

                    // Two OSGEMMs: out_A = x_re @ [W_re | W_im], out_B = x_im @ [W_re | W_im]
                    set_osgemm_streamer_csr((uint32_t)ptr_x_re_b, M3_R0_ss, M3_R0_tb, M3_R0_ts,
                                            (uint32_t)ptr_W_pp[cbuf], M3_R1_ss, M3_R1_tb, M3_R1_ts, (uint32_t)ptr_outA,
                                            M3_W0_ss, M3_W0_tb, M3_W0_ts);
                    set_simbacore_csr(M3_OSGEMM, seqLen, M3_dPerB, M3_dInner_cat, 1, 1);

                    // Start A, then preload B
                    _set_simbacore_start();
                    _set_streamer_start();
                    write_csr(STREAMER_START_CSR, 0);
                    write_csr(SIMBACORE_START, 0);
                    write_csr(BASE_PTR_READER_0_LOW, (uint32_t)ptr_x_im_b);
                    write_csr(BASE_PTR_WRITER_0_LOW, (uint32_t)ptr_outB);
                    while (read_csr(SIMBACORE_BUSY));
                    while (read_csr(STREAMER_BUSY_CSR));
                    simbacore_cycles += read_simbacore_perf_counter();

                    // Start B, then preload the first SIMD pass of the real side
                    _set_simbacore_start();
                    _set_streamer_start();
                    write_csr(STREAMER_START_CSR, 0);
                    write_csr(SIMBACORE_START, 0);
                    set_simd_streamer_csr((uint32_t)ptr_outA, M3_R7_widen_ss, M3_R7_widen_tb, M3_R7_widen_ts,
                                          (uint32_t)(ptr_outB + M3_length_d_tile), M3_R13_fp8_ss, M3_R13_fp8_tb,
                                          M3_R13_fp8_ts,  //
                                          (uint32_t)ptr_bf16_a, M3_W3_widen_ss, M3_W3_widen_tb, M3_W3_widen_ts);
                    while (read_csr(SIMBACORE_BUSY));
                    while (read_csr(STREAMER_BUSY_CSR));
                    simbacore_cycles += read_simbacore_perf_counter();

                    uint8_t* ptr_rr = ptr_outA;
                    uint8_t* ptr_ri = ptr_outA + M3_length_d_tile;
                    uint8_t* ptr_ir = ptr_outB;
                    uint8_t* ptr_ii = ptr_outB + M3_length_d_tile;

                    // ---- SIMD fuse for this tile (both sides, 2 launches each) ----
                    for (int side = 0; side < 2; side++) {
                        uint8_t* pos     = (side == 0) ? ptr_rr : ptr_ri;
                        uint8_t* neg     = (side == 0) ? ptr_ii : ptr_ir;
                        uint16_t* bias_b = ((side == 0) ? ptr_b_re_pp[bbuf] : ptr_b_im_pp[bbuf]);
                        // bias of this tile
                        bias_b             = (uint16_t*)((uint8_t*)bias_b + tile * M3_length_bias_mini_tile);
                        uint8_t* out_t     = (side == 0) ? ptr_out_re_pp[obuf] : ptr_out_im_pp[obuf];
                        uint32_t binop_fp8 = (side == 0) ? M3_SIMD_SUB_FP8_REQUANT : M3_SIMD_ADD_FP8_REQUANT;

                        // pass1': FP8 binop + requant: pos (+/-) neg -> bf16_a
                        if (side == 0) {
                            // Streamers preloaded during OSGEMM B
                            set_simbacore_csr(binop_fp8, seqLen, M3_dPerB_tile, M3_dPerB_tile, 1, 1);
                        } else {
                            set_simd_streamer_csr((uint32_t)pos, M3_R7_widen_ss, M3_R7_widen_tb, M3_R7_widen_ts,
                                                  (uint32_t)neg, M3_R13_fp8_ss, M3_R13_fp8_tb, M3_R13_fp8_ts,
                                                  (uint32_t)ptr_bf16_a, M3_W3_widen_ss, M3_W3_widen_tb,
                                                  M3_W3_widen_ts);
                            write_csr(MODE, binop_fp8);
                        }
                        _set_simbacore_start();
                        _set_streamer_start();
                        write_csr(STREAMER_START_CSR, 0);
                        write_csr(SIMBACORE_START, 0);
                        while (read_csr(SIMBACORE_BUSY));
                        while (read_csr(STREAMER_BUSY_CSR));
                        simbacore_cycles += read_simbacore_perf_counter();

                        // pass2': BF16 ADD bias + requant (+ ReLU in layer 1) -> out tile (FP8)
                        set_simd_streamer_csr((uint32_t)ptr_bf16_a, M3_R7_bf16_ss, M3_R7_bf16_tb, M3_R7_bf16_ts,
                                              (uint32_t)bias_b, M3_R13_bias_ss, M3_R13_bias_tb, M3_R13_bias_ts,
                                              (uint32_t)out_t, M3_W3_fp8_ss, M3_W3_fp8_tb, M3_W3_fp8_ts);
                        write_csr(MODE, add_bias_mode);
                        _set_simbacore_start();
                        _set_streamer_start();
                        write_csr(STREAMER_START_CSR, 0);
                        write_csr(SIMBACORE_START, 0);
                        while (read_csr(SIMBACORE_BUSY));
                        while (read_csr(STREAMER_BUSY_CSR));
                        simbacore_cycles += read_simbacore_perf_counter();
                    }
                    r13_safe_disable();
                }

                snrt_cluster_hw_barrier();
            }

            // Spill the last tile
            if (snrt_is_dm_core()) {
                uint32_t st = nb_tiles - 1;
                int sbuf    = st & 1;
                snrt_dma_start_1d(layer_out_re_l3 + b * M3_length_out_branch + st * M3_length_d_tile,
                                  ptr_out_re_pp[sbuf], M3_length_d_tile);
                snrt_dma_start_1d(layer_out_im_l3 + b * M3_length_out_branch + st * M3_length_d_tile,
                                  ptr_out_im_pp[sbuf], M3_length_d_tile);
                snrt_dma_wait_all();
            }
            snrt_cluster_hw_barrier();
        }
    }

    // --- Verification ---
    if (snrt_global_core_idx() == 0) {
        uint32_t end_cycles = snrt_mcycle();
        printf("[%u cc] Simbacore elapsed time: %u cycles\n", end_cycles, simbacore_cycles);
        printf("[%u cc] Snitch elapsed time: %u cycles\n", end_cycles, end_cycles - start_cycles);

        err += check_result_sample(l3_out_l1_re, M3_output_1_real, M3_test_samples_output_1_real, nb_test_samples,
                                   "l1_real");
        err += check_result_sample(l3_out_l1_im, M3_output_1_imag, M3_test_samples_output_1_imag, nb_test_samples,
                                   "l1_imag");
        err += check_result_sample(l3_out_l2_re, M3_output_2_real, M3_test_samples_output_2_real, nb_test_samples,
                                   "l2_real");
        err += check_result_sample(l3_out_l2_im, M3_output_2_imag, M3_test_samples_output_2_imag, nb_test_samples,
                                   "l2_imag");
        printf("%s: %u/%d errors.\n", err ? "FAIL" : "PASS", err, 4 * nb_test_samples);
    }

    snrt_cluster_hw_barrier();
    return err;
}
