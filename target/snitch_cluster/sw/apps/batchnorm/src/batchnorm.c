// Copyright 2025 KU Leuven.
// Not released under license. All rights reserved.
//
// Author: Robin Geens <robin.geens@kuleuven.be>
//
// Folded BatchNorm + ReLU in one SIMD pass: out = ReLU(x * scale + shift), with a scale and shift per channel.
// See docs/dataflow/03_simd_kernels.md.

#include <stdint.h>

#include "../data/data.h"
#include "snax-simbacore-lib.h"

// Start/wait for a SIMD pass, which uses no delayed streamers (R10/R11)
static inline void simd_start(uint32_t mode) {
    write_csr(MODE, mode);
    _set_streamer_start();
    _set_simbacore_start();
    write_csr(STREAMER_START_CSR, 0);
    write_csr(SIMBACORE_START, 0);
}
static inline void simd_wait(void) {
    while (read_csr(SIMBACORE_BUSY));
    while (read_csr(STREAMER_BUSY_CSR));
}

int test() {
    int err = 0;

    void* tcdm_base_ptr      = snrt_l1_next();
    uint16_t* ptr_x          = (uint16_t*)(tcdm_base_ptr + M10_addr_x);
    uint16_t* ptr_scaleshift = (uint16_t*)(tcdm_base_ptr + M10_addr_scaleshift);
    uint16_t* ptr_out        = (uint16_t*)(tcdm_base_ptr + M10_addr_out);

    uint32_t start_cycles = 0;

    if (snrt_global_core_idx() == 0) {
        printf("\nStarting program: BatchNorm + ReLU (%u x %u)\n\n", seqLen, channels);
        printf("Expected L1 TCDM usage: %u B (%u KiB)\n", (uint32_t)L1_TCDM_PEAK_BYTES,
               (uint32_t)(L1_TCDM_PEAK_BYTES / 1024));
        init_cycle_counter();
        start_cycles = snrt_mcycle();

        // Write the streamer program while the DM core loads the data
        set_simd_streamer_csr((uint32_t)ptr_x, M10_R7_xw_ss, M10_R7_xw_tb, M10_R7_xw_ts,                 //
                              (uint32_t)ptr_scaleshift, M10_R13_vec_ss, M10_R13_vec_tb, M10_R13_vec_ts,  //
                              (uint32_t)ptr_out, M10_W3_xw_ss, M10_W3_xw_tb, M10_W3_xw_ts);
    }

    // Load activations + interleaved per-channel scale/shift from L3.
    if (snrt_is_dm_core()) {
        snrt_dma_start_1d(ptr_x, M10_x, M10_length_x);
        snrt_dma_start_1d(ptr_scaleshift, M10_scaleshift, M10_length_scaleshift);
        snrt_dma_wait_all();
    }

    snrt_cluster_hw_barrier();

    if (snrt_global_core_idx() == 0) {
        // n_acc = outputs per (scale, shift) pair
        set_simbacore_simd_n_acc(seqLen / simdLanes_bf16);
        simd_start(M48_SIMD_FMA_HOLD_BF16_RELU);
        simd_wait();

        uint32_t end_cycles = snrt_mcycle();
        printf("[%u cc] Simbacore elapsed time: %u cycles\n", end_cycles, read_simbacore_perf_counter());
        printf("[%u cc] Snitch elapsed time: %u cycles\n", end_cycles, end_cycles - start_cycles);

        err += check_result_sample_u16(ptr_out, M10_out, M10_test_samples_out, nb_test_samples, "out");

        printf("Test BatchNorm + ReLU: (%u x %u)\n", seqLen, channels);
        printf("%s: %u/%d errors.\n", err ? "FAIL" : "PASS", err, nb_test_samples);
    }

    snrt_cluster_hw_barrier();
    return err;
}

int main() { return test(); }
