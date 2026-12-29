// Copyright 2025 KU Leuven.
// Not released under license. All rights reserved.
//
// Author: Robin Geens <robin.geens@kuleuven.be>
//
// RMSNorm plus residual, tiled in seqLen: out = rmsnorm(x) * weight + y.
// See docs/dataflow/14_rmsnorm_tiled.md.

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

static inline void normalize_tile(uint16_t* ptr_x, uint16_t* ptr_y, uint16_t* ptr_rms, uint16_t* ptr_x_next) {
    // Every pass writes the streamer program of the next one while it runs

    // 1. rms = Sum(x^2) per token
    set_simbacore_simd_n_acc(dModel);  // reduction length
    simd_start(M13_SIMD_RMS_BF16);
    set_simd_streamer_no_b((uint32_t)ptr_rms, M12_R7_rms_ss, M12_R7_rms_tb, M12_R7_rms_ts,  // preload pass 2
                           (uint32_t)ptr_rms, M12_W3_rms_ss, M12_W3_rms_tb, M12_W3_rms_ts);
    simd_wait();

    // 2. rms = 1/sqrt(rms)   (the 1/D of the mean is folded into weight)
    simd_start(M45_SIMD_RSQRT_BF16);
    set_simd_streamer_csr((uint32_t)ptr_x, M12_R7_x_ss, M12_R7_x_tb, M12_R7_x_ts,                    // preload pass 3
                          (uint32_t)ptr_rms, M12_R13_x_rms_ss, M12_R13_x_rms_tb, M12_R13_x_rms_ts,   //
                          (uint32_t)ptr_x, M12_W3_x_ss, M12_W3_x_tb, M12_W3_x_ts);
    simd_wait();

    // 3. x = x * rms   (rms broadcast over D)
    simd_start(M10_SIMD_MUL_BF16);
    set_simd_streamer_csr((uint32_t)ptr_x, M12_R7_x_w_ss, M12_R7_x_w_tb, M12_R7_x_w_ts,  // preload pass 4
                          (uint32_t)ptr_y, M12_R13_y_ss, M12_R13_y_tb, M12_R13_y_ts,     //
                          (uint32_t)ptr_x, M12_W3_x_w_ss, M12_W3_x_w_tb, M12_W3_x_w_ts);
    simd_wait();

    // 4. x = x * weight + y   (a weight row is held for n_acc outputs)
    set_simbacore_simd_n_acc(M12_L_tile / simdLanes_bf16);
    simd_start(M49_SIMD_FMA_STREAM_BF16);
    set_simd_streamer_no_b((uint32_t)ptr_x_next, M12_R7_x_ss, M12_R7_x_tb, M12_R7_x_ts,  // preload next tile's pass 1
                           (uint32_t)ptr_rms, M12_W3_rms_ss, M12_W3_rms_tb, M12_W3_rms_ts);
    simd_wait();

    // Fence before the DM core moves this slot out
    asm volatile("fence" ::: "memory");
}

int test() {
    int err = 0;

    // TCDM layout: one rms scratch + two x slots + two y slots
    void* base        = snrt_l1_next();
    uint16_t* ptr_rms = (uint16_t*)base;
    uint16_t* ptr_x[2];
    ptr_x[0] = (uint16_t*)((uint8_t*)ptr_rms + M12_length_rms_tile);
    ptr_x[1] = (uint16_t*)((uint8_t*)ptr_x[0] + M12_length_x_tile);
    uint16_t* ptr_y[2];  // per slot: weight row at offset 0, y tile at offset length_weight
    // +32 B: another bank group than the x slots
    ptr_y[0] = (uint16_t*)((uint8_t*)ptr_x[1] + M12_length_x_tile + 32);
    ptr_y[1] = (uint16_t*)((uint8_t*)ptr_y[0] + M12_length_y_slot);

    uint32_t start_cycles           = 0;
    uint32_t simbacore_cycles_total = 0;

    // L3 staging buffer for the normalized output (full seqLen x dModel).
    static uint8_t* l3_out;

    if (snrt_global_core_idx() == 0) {
        printf("\nStarting program: RMSNorm+residual tiled (seqLen=%u dModel=%u nb_tiles=%u L_tile=%u)\n\n", seqLen,
               dModel, nb_tiles, M12_L_tile);
        printf("Expected L1 TCDM usage: %u B (%u KiB)\n", (uint32_t)L1_TCDM_PEAK_BYTES,
               (uint32_t)(L1_TCDM_PEAK_BYTES / 1024));
        init_cycle_counter();
        start_cycles = snrt_mcycle();

        // Reserve the putc_buffer region
        (void)snrt_l3alloc(16 * 1024);
        l3_out = (uint8_t*)snrt_l3alloc((uint32_t)nb_tiles * M12_length_x_tile);
    }

    // Load the folded weight row into both y slots + the first x and y tiles.
    if (snrt_is_dm_core()) {
        snrt_dma_start_1d((uint8_t*)ptr_y[0], (uint8_t*)M12_weight, M12_length_weight);
        snrt_dma_start_1d((uint8_t*)ptr_y[1], (uint8_t*)M12_weight, M12_length_weight);
        snrt_dma_start_1d((uint8_t*)ptr_x[0], (uint8_t*)M12_x, M12_length_x_tile);
        snrt_dma_start_1d((uint8_t*)ptr_y[0] + M12_length_weight, (uint8_t*)M12_y, M12_length_x_tile);
        snrt_dma_wait_all();
    }
    snrt_cluster_hw_barrier();

    // Streamer program of tile 0's first pass
    if (snrt_global_core_idx() == 0)
        set_simd_streamer_no_b((uint32_t)ptr_x[0], M12_R7_x_ss, M12_R7_x_tb, M12_R7_x_ts,  //
                               (uint32_t)ptr_rms, M12_W3_rms_ss, M12_W3_rms_tb, M12_W3_rms_ts);

    // While the SIMD core normalizes tile n (slot n&1), the DM core stores tile n-1 and loads tile n+1 (other slot)
    for (uint32_t n = 0; n < nb_tiles; n++) {
        uint32_t s     = n & 1;
        uint32_t other = s ^ 1;

        if (snrt_is_dm_core()) {
            if (n >= 1)
                snrt_dma_start_1d(l3_out + (n - 1) * M12_length_x_tile, (uint8_t*)ptr_x[other], M12_length_x_tile);
            if (n + 1 < nb_tiles) {
                snrt_dma_start_1d((uint8_t*)ptr_x[other], (uint8_t*)M12_x + (n + 1) * M12_length_x_tile,
                                  M12_length_x_tile);
                snrt_dma_start_1d((uint8_t*)ptr_y[other] + M12_length_weight,
                                  (uint8_t*)M12_y + (n + 1) * M12_length_x_tile, M12_length_x_tile);
            }
        }

        if (snrt_global_core_idx() == 0) {
            normalize_tile(ptr_x[s], ptr_y[s], ptr_rms, ptr_x[other]);  // dead preload on the last tile
            simbacore_cycles_total += read_simbacore_perf_counter();
        }

        snrt_cluster_hw_barrier();                   // compute tile n done
        if (snrt_is_dm_core()) snrt_dma_wait_all();  // tile n+1 input ready, tile n-1 output drained
        snrt_cluster_hw_barrier();
    }

    // Store the last tile
    if (snrt_is_dm_core()) {
        snrt_dma_start_1d(l3_out + (nb_tiles - 1) * M12_length_x_tile, (uint8_t*)ptr_x[(nb_tiles - 1) & 1],
                          M12_length_x_tile);
        snrt_dma_wait_all();
    }
    snrt_cluster_hw_barrier();

    if (snrt_global_core_idx() == 0) {
        uint32_t end_cycles = snrt_mcycle();
        printf("[%u cc] Simbacore elapsed time: %u cycles\n", end_cycles, simbacore_cycles_total);
        printf("[%u cc] Snitch elapsed time: %u cycles\n", end_cycles, end_cycles - start_cycles);

        err += check_result_sample_u16((uint16_t*)l3_out, M12_out, M12_test_samples_expected, nb_test_samples, "out");

        printf("Test RMSNorm+residual tiled: (%u x %u), nb_tiles=%u\n", seqLen, dModel, nb_tiles);
        printf("%s: %u/%d errors.\n", err ? "FAIL" : "PASS", err, nb_test_samples);
    }

    snrt_cluster_hw_barrier();
    return err;
}

int main() { return test(); }
