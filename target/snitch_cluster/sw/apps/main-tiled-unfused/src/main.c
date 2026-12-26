// Copyright 2025 KU Leuven.
// Not released under license. All rights reserved.
//
// Author: Robin Geens <robin.geens@kuleuven.be>
//
// main-tiled without layer fusion: Phase 2 runs its three stages one after another over all tiles,
// with z and y through L3. See docs/dataflow/04_mamba_main.md §main-tiled-unfused for the dataflow.

#include "helper.c"
#include "snax-simbacore-lib.h"

// Streamer program of tile t in Phase 2 pass p (0: osCore z, 1: switchCore+SUC y, 2: isCore out).
// The other passes' ports are off (zero outer temporal bound). Slots alternate per tile.
static void set_p2_tile(int p, uint32_t t, uint8_t* const* ow, uint8_t* const* dw1, uint8_t* const* dw2,
                        uint8_t* const* db, uint8_t* const* A, uint8_t* const* D, uint8_t* const* iw,
                        uint8_t* const* x, uint8_t* const* z, uint8_t* const* y) {
    const int s = t & 1;

    write_csr(BASE_PTR_READER_1_LOW, (uint32_t)ow[s]);
    write_csr(BASE_PTR_WRITER_0_LOW, (uint32_t)z[s]);
    write_csr(T_BOUND_BASE_READER_0, p == 0 ? M2_R0_tb[0] : 0);
    write_csr(T_BOUND_BASE_READER_1, p == 0 ? M2_R1_tb[0] : 0);
    write_csr(T_BOUND_BASE_WRITER_0, p == 0 ? M2_W0_tb[0] : 0);

    write_csr(BASE_PTR_READER_3_LOW, (uint32_t)dw1[s]);
    write_csr(BASE_PTR_READER_4_LOW, (uint32_t)db[s]);
    write_csr(BASE_PTR_READER_5_LOW, (uint32_t)dw2[s]);
    write_csr(BASE_PTR_READER_6_LOW, (uint32_t)A[s]);
    write_csr(BASE_PTR_READER_8_LOW, (uint32_t)D[s]);
    write_csr(BASE_PTR_READER_9_LOW, (uint32_t)x[s]);
    write_csr(BASE_PTR_READER_10_LOW, (uint32_t)z[s]);
    write_csr(BASE_PTR_WRITER_2_LOW, (uint32_t)y[s]);
    write_csr(T_BOUND_BASE_READER_2, p == 1 ? M2_R2_tb[0] : 0);
    write_csr(T_BOUND_BASE_READER_3, p == 1 ? M2_R3_tb[0] : 0);
    write_csr(T_BOUND_BASE_READER_4, p == 1 ? M2_R4_tb[0] : 0);
    write_csr(T_BOUND_BASE_READER_5, p == 1 ? M2_R5_tb[0] : 0);
    write_csr(T_BOUND_BASE_READER_6, p == 1 ? M2_R6_tb[0] : 0);
    write_csr(T_BOUND_BASE_READER_7, p == 1 ? M2_R7_tb[0] : 0);
    write_csr(T_BOUND_BASE_READER_8, p == 1 ? M2_R8_tb[0] : 0);
    write_csr(T_BOUND_BASE_READER_9, p == 1 ? M2_R9_tb[0] : 0);
    write_csr(T_BOUND_BASE_READER_10, p == 1 ? M2_R10_tb[0] : 0);
    write_csr(T_BOUND_BASE_WRITER_2, p == 1 ? M2_W2_tb[0] : 0);

    write_csr(BASE_PTR_READER_11_LOW, (uint32_t)y[s]);
    write_csr(BASE_PTR_READER_12_LOW, (uint32_t)iw[s]);
    write_csr(T_BOUND_BASE_READER_11, p == 2 ? M2_R11_tb[0] : 0);
    write_csr(T_BOUND_BASE_READER_12, p == 2 ? M2_R12_tb[0] : 0);
    write_csr(T_BOUND_BASE_READER_13, p == 2 ? M2_R13_tb[0] : 0);
    write_csr(T_BOUND_BASE_WRITER_3, p == 2 ? M2_W3_tb[0] : 0);
}

int test_phase1_and_2() {
    int err = 0;

    // ---- L3 staging buffers. Reserve 16 KiB at the L3 base to skip putc_buffer
    // (see memory note about snrt_l3alloc/putc_buffer overlap).
    //   conv_out_l3 : P1 spills here, P2 fetches into x_tile slots.
    //   z_l3, y_l3  : P2 spills here per-tile (z and y stay tile-sized in TCDM, full in L3).
    static uint8_t* ptr_conv_out_l3 = NULL;
    static uint8_t* ptr_z_l3        = NULL;
    static uint8_t* ptr_y_l3        = NULL;
    if (snrt_global_core_idx() == 0) {
        (void)snrt_l3alloc(16 * 1024);
        ptr_conv_out_l3 = (uint8_t*)snrt_l3alloc(M1_length_conv_out);
        ptr_z_l3        = (uint8_t*)snrt_l3alloc(M2_length_z);
        ptr_y_l3        = (uint8_t*)snrt_l3alloc(M2_length_y);
    }
    snrt_cluster_hw_barrier();

    // ---- FULL TCDM buffers. Base aligned to the swizzle key period so datagen's
    // bc_swizzle phase anchor (iscore_out at base + align256(M1_length_oscore_in)) holds.
    void* tcdm_base_ptr = (void*)(((uintptr_t)snrt_l1_next() + 2047u) & ~(uintptr_t)2047u);

    uint8_t* ptr_oscore_in = (uint8_t*)tcdm_base_ptr;
    uint8_t* ptr_iscore_out_P1 =
        (uint8_t*)(((uintptr_t)(ptr_oscore_in + M1_length_oscore_in) + 255u) & ~(uintptr_t)255u);
    uint8_t* ptr_dt_in          = ptr_iscore_out_P1;
    uint8_t* ptr_BC             = ptr_dt_in + M2_dt_to_BC_offset;
    uint16_t* ptr_iscore_out_P2 = (uint16_t*)(ptr_iscore_out_P1 + M1_length_iscore_out);

#define _ALIGN64(p) ((uint8_t*)(((uintptr_t)(p) + 63u) & ~(uintptr_t)63u))

    uint8_t* pingpong_base_ptr = _ALIGN64((uint8_t*)ptr_iscore_out_P2 + M2_length_iscore_out);

    // ---- Phase 1 ping-pong slots. Last entry (conv_out_tile) is the W1 destination.
    uint8_t* ptr_oscore_weight_P1[2] = {
        pingpong_base_ptr,
        _ALIGN64(pingpong_base_ptr + M1_length_oscore_weight_tile),
    };
    uint8_t* ptr_conv_weight[2] = {
        _ALIGN64(ptr_oscore_weight_P1[1] + M1_length_oscore_weight_tile),
        _ALIGN64(_ALIGN64(ptr_oscore_weight_P1[1] + M1_length_oscore_weight_tile) + M1_length_conv_weight_tile),
    };
    uint8_t* ptr_conv_bias[2] = {
        _ALIGN64(ptr_conv_weight[1] + M1_length_conv_weight_tile),
        _ALIGN64(_ALIGN64(ptr_conv_weight[1] + M1_length_conv_weight_tile) + M1_length_conv_bias_tile),
    };
    uint8_t* ptr_iscore_weight_P1[2] = {
        _ALIGN64(ptr_conv_bias[1] + M1_length_conv_bias_tile),
        _ALIGN64(_ALIGN64(ptr_conv_bias[1] + M1_length_conv_bias_tile) + M1_length_iscore_weight_tile),
    };
    uint8_t* ptr_conv_out_tile[2] = {
        _ALIGN64(ptr_iscore_weight_P1[1] + M1_length_iscore_weight_tile),
        _ALIGN64(_ALIGN64(ptr_iscore_weight_P1[1] + M1_length_iscore_weight_tile) + M1_length_conv_out_tile),
    };

    // ---- Phase 2 ping-pong slots. Overlays Phase 1's ping-pong region.
    uint8_t* ptr_oscore_weight_P2[2] = {
        pingpong_base_ptr,
        _ALIGN64(pingpong_base_ptr + M2_length_oscore_weight_tile),
    };
    uint8_t* ptr_dt_weight_1[2] = {
        _ALIGN64(ptr_oscore_weight_P2[1] + M2_length_oscore_weight_tile),
        _ALIGN64(_ALIGN64(ptr_oscore_weight_P2[1] + M2_length_oscore_weight_tile) + M2_length_dt_weight_1_tile),
    };
    uint8_t* ptr_dt_weight_2[2] = {
        _ALIGN64(ptr_dt_weight_1[1] + M2_length_dt_weight_1_tile),
        _ALIGN64(_ALIGN64(ptr_dt_weight_1[1] + M2_length_dt_weight_1_tile) + M2_length_dt_weight_2_tile),
    };
    uint8_t* ptr_dt_bias[2] = {
        _ALIGN64(ptr_dt_weight_2[1] + M2_length_dt_weight_2_tile),
        _ALIGN64(_ALIGN64(ptr_dt_weight_2[1] + M2_length_dt_weight_2_tile) + M2_length_dt_bias_tile),
    };
    uint8_t* ptr_A[2] = {
        _ALIGN64(ptr_dt_bias[1] + M2_length_dt_bias_tile),
        _ALIGN64(_ALIGN64(ptr_dt_bias[1] + M2_length_dt_bias_tile) + M2_length_A_tile),
    };
    uint8_t* ptr_D[2] = {
        _ALIGN64(ptr_A[1] + M2_length_A_tile),
        _ALIGN64(_ALIGN64(ptr_A[1] + M2_length_A_tile) + M2_length_D_tile),
    };
    uint8_t* ptr_iscore_weight_P2[2] = {
        _ALIGN64(ptr_D[1] + M2_length_D_tile),
        _ALIGN64(_ALIGN64(ptr_D[1] + M2_length_D_tile) + M2_length_iscore_weight_tile),
    };
    uint8_t* ptr_x_tile[2] = {
        _ALIGN64(ptr_iscore_weight_P2[1] + M2_length_iscore_weight_tile),
        _ALIGN64(_ALIGN64(ptr_iscore_weight_P2[1] + M2_length_iscore_weight_tile) + M2_length_x_tile),
    };
    // z_tile and y_tile ping-pong: written by W0/W2 in one launch, read by R10/R11 one launch
    // later (and spilled to L3 during that launch).
    uint8_t* ptr_z_tile[2] = {
        _ALIGN64(ptr_x_tile[1] + M2_length_x_tile),
        _ALIGN64(_ALIGN64(ptr_x_tile[1] + M2_length_x_tile) + M2_length_z_tile),
    };
    uint8_t* ptr_y_tile[2] = {
        _ALIGN64(ptr_z_tile[1] + M2_length_z_tile),
        _ALIGN64(_ALIGN64(ptr_z_tile[1] + M2_length_z_tile) + M2_length_y_tile),
    };
#undef _ALIGN64

    snrt_cluster_hw_barrier();

    uint32_t start_cycles            = 0;
    uint32_t simbacore_cycles_phase1 = 0;
    uint32_t simbacore_cycles_pass[3] = {0, 0, 0};  // Phase 2, per pass
    static uint32_t _p1_dma_done = 0, _p1_compute_done = 0;

    const uint32_t K_i = M1_dInner_tile / dInnerUnroll;  // K-steps per DMA tile (P1, P2 share)

    if (snrt_global_core_idx() == 0) {
        printf("\nStarting program: Mamba main tiled (L=%d, dModel=%d, nb_tiles=%d, K_i=%u, x-tiled via L3)\n\n",
               seqLen, dModel, nb_tiles, K_i);
        printf("Expected L1 TCDM usage: %u KiB\n", (uint32_t)(L1_TCDM_PEAK_BYTES / 1024));

        init_cycle_counter();
        start_cycles = snrt_mcycle();
        set_streamer_phase1((uint32_t)ptr_oscore_in, (uint32_t)ptr_oscore_weight_P1[0], (uint32_t)ptr_conv_weight[0],
                            (uint32_t)ptr_conv_bias[0], (uint32_t)ptr_iscore_weight_P1[0], (uint32_t)ptr_iscore_out_P1,
                            (uint32_t)ptr_conv_out_tile[0]);
        if (bc_swizzle) {  // produce dt_BC through the XOR swizzle
            write_csr(ADDR_REMAP_INDEX_READER_13, 1);
            write_csr(ADDR_REMAP_INDEX_WRITER_3, 1);
        }
        set_simbacore_csr(M28_PHASE1_NO_REQUANT, seqLen, dModel, M1_dInner_tile, dtRank, xProjDim);
    }

    // Preload Phase 1 non-tiled inputs. Bias goes into the psum buffer (where R13 reads).
    if (snrt_is_dm_core()) {
        snrt_dma_start_1d(ptr_oscore_in, M1_oscore_in, M1_length_oscore_in);
        snrt_dma_start_1d(ptr_iscore_out_P1, M1_iscore_bias, M1_length_iscore_out);
        snrt_dma_wait_all();
    }

    snrt_cluster_hw_barrier();

    /////////////////////////////////
    //////// Phase 1 ////////////////
    /////////////////////////////////

    for (uint32_t i = 0; i < nb_tiles + 2; i++) {
        int buf = i % 2;

        // Stage I: load next tile's data
        if (i < nb_tiles && snrt_is_dm_core()) {
            snrt_dma_start_1d(ptr_oscore_weight_P1[buf], M1_oscore_weight + i * M1_stride_oscore_weight_tile,
                              M1_length_oscore_weight_tile);
            snrt_dma_start_1d(ptr_conv_weight[buf], M1_conv_weight + i * M1_stride_conv_weight_tile,
                              M1_length_conv_weight_tile);
            snrt_dma_start_1d(ptr_conv_bias[buf], M1_conv_bias + i * M1_stride_conv_bias_tile,
                              M1_length_conv_bias_tile);
            snrt_dma_start_1d(ptr_iscore_weight_P1[buf], M1_iscore_weight + i * M1_stride_iscore_weight_tile,
                              M1_length_iscore_weight_tile);
        }

        // Stage II: compute tile
        if (i >= 1 && i <= nb_tiles && snrt_global_core_idx() == 0) {
            uint32_t tile      = i - 1;
            bool is_final_tile = (tile == nb_tiles - 1);

            // Tile 0: base ptrs set by initial setup. Tile > 0: preloaded in prev iter.
            // Final tile: same streamer config, only MODE changes.
            // The BankTransposer is gated on isCoreOutIsFinal, so it only fires on the
            // last K-step within the M1_PHASE1 invocation. Intermediate psum accumulation
            // uses standard layout and the same buffer is safe for both R13 and W3.
            if (is_final_tile) write_csr(MODE, M1_PHASE1);
            _set_streamer_start();
            _set_simbacore_start();
            // TODO why do we do this?
            write_csr(STREAMER_START_CSR, 0);
            write_csr(SIMBACORE_START, 0);
            if (!is_final_tile) {
                uint32_t next_tile = tile + 1;
                int nbuf           = next_tile % 2;
                write_csr(BASE_PTR_READER_1_LOW, (uint32_t)ptr_oscore_weight_P1[nbuf]);
                write_csr(BASE_PTR_READER_3_LOW, (uint32_t)ptr_conv_weight[nbuf]);
                write_csr(BASE_PTR_READER_4_LOW, (uint32_t)ptr_conv_bias[nbuf]);
                write_csr(BASE_PTR_READER_12_LOW, (uint32_t)ptr_iscore_weight_P1[nbuf]);
                write_csr(BASE_PTR_WRITER_1_LOW, (uint32_t)ptr_conv_out_tile[nbuf]);
            }

            while (read_csr(SIMBACORE_BUSY));
            while (read_csr(STREAMER_BUSY_CSR));
            simbacore_cycles_phase1 += read_simbacore_perf_counter();
            if (i == 1) _p1_compute_done = snrt_mcycle();
            // Keep track of liveliness
            // printf("[%u cc] P1 tile %u/%d done\n", snrt_mcycle(), tile + 1, nb_tiles);
        }

        if (i >= 2 && snrt_is_dm_core()) {
            uint32_t spill_tile = i - 2;
            int sbuf            = spill_tile % 2;
            snrt_dma_start_1d(ptr_conv_out_l3 + spill_tile * M1_stride_conv_out_tile, ptr_conv_out_tile[sbuf],
                              M1_length_conv_out_tile);
        }

        if (snrt_is_dm_core()) {
            snrt_dma_wait_all();
            if (i == 1) _p1_dma_done = snrt_mcycle();
        }

        snrt_cluster_hw_barrier();
    }

    if (snrt_global_core_idx() == 0) printf("[%u cc] P1 done, starting P2 bias preload\n", snrt_mcycle());

    if (snrt_is_dm_core()) {
        snrt_dma_start_1d(ptr_iscore_out_P2, M2_iscore_bias, M2_length_iscore_out);
        snrt_dma_wait_all();
    }

    snrt_cluster_hw_barrier();

    /////////////////////////////////
    //////// Phase 2 ////////////////
    /////////////////////////////////
    // Pass 0: osCore z -> L3. Pass 1: switchCore+SUC y (x and z from L3) -> L3. Pass 2: isCore out (y from L3).
    // Each pass pipelines like Phase 1: load tile i, launch tile i-1, spill tile i-2.

    if (snrt_global_core_idx() == 0) {
        set_streamer_phase2((uint32_t)ptr_oscore_in, (uint32_t)ptr_oscore_weight_P2[0], (uint32_t)ptr_z_tile[0],
                            (uint32_t)ptr_dt_in, (uint32_t)ptr_dt_weight_1[0], (uint32_t)ptr_dt_weight_2[0],
                            (uint32_t)ptr_dt_bias[0], (uint32_t)ptr_x_tile[0], (uint32_t)ptr_A[0], (uint32_t)ptr_BC,
                            (uint32_t)ptr_D[0], (uint32_t)ptr_y_tile[0], (uint32_t)ptr_iscore_weight_P2[0],
                            (uint32_t)ptr_iscore_out_P2);
        if (bc_swizzle) {  // read dt/BC through the swizzle; P2's own psum R13/W3 back to identity
            write_csr(ADDR_REMAP_INDEX_READER_13, 0);
            write_csr(ADDR_REMAP_INDEX_WRITER_3, 0);
            write_csr(ADDR_REMAP_INDEX_READER_2, 1);
            write_csr(ADDR_REMAP_INDEX_READER_7, 1);
        }
        set_simbacore_csr(M3_OSGEMM, seqLen, dModel, M2_dInner_tile, dtRank, dModel);
    }

    for (int p = 0; p < 3; p++) {
        if (snrt_global_core_idx() == 0)
            set_p2_tile(p, 0, ptr_oscore_weight_P2, ptr_dt_weight_1, ptr_dt_weight_2, ptr_dt_bias, ptr_A, ptr_D,
                        ptr_iscore_weight_P2, ptr_x_tile, ptr_z_tile, ptr_y_tile);
        snrt_cluster_hw_barrier();

        for (uint32_t i = 0; i < nb_tiles + 2; i++) {
            // Stage I: load tile i, spill tile i-2 (both in slot i % 2)
            if (snrt_is_dm_core()) {
                int buf = i % 2;
                if (i < nb_tiles && p == 0) {
                    snrt_dma_start_1d(ptr_oscore_weight_P2[buf], M2_oscore_weight + i * M2_stride_oscore_weight_tile,
                                      M2_length_oscore_weight_tile);
                } else if (i < nb_tiles && p == 1) {
                    snrt_dma_start_1d(ptr_dt_weight_1[buf], M2_dt_weight_1 + i * M2_stride_dt_weight_1_tile,
                                      M2_length_dt_weight_1_tile);
                    snrt_dma_start_1d(ptr_dt_weight_2[buf], M2_dt_weight_2 + i * M2_stride_dt_weight_2_tile,
                                      M2_length_dt_weight_2_tile);
                    snrt_dma_start_1d(ptr_dt_bias[buf], M2_dt_bias + i * M2_stride_dt_bias_tile,
                                      M2_length_dt_bias_tile);
                    snrt_dma_start_1d(ptr_A[buf], M2_suc_A + i * M2_stride_A_tile, M2_length_A_tile);
                    snrt_dma_start_1d(ptr_D[buf], M2_suc_D + i * M2_stride_D_tile, M2_length_D_tile);
                    snrt_dma_start_1d(ptr_x_tile[buf], ptr_conv_out_l3 + i * M2_stride_x_tile, M2_length_x_tile);
                    snrt_dma_start_1d(ptr_z_tile[buf], ptr_z_l3 + i * M2_stride_z_tile, M2_length_z_tile);
                } else if (i < nb_tiles) {
                    snrt_dma_start_1d(ptr_iscore_weight_P2[buf], M2_iscore_weight + i * M2_stride_iscore_weight_tile,
                                      M2_length_iscore_weight_tile);
                    snrt_dma_start_1d(ptr_y_tile[buf], ptr_y_l3 + i * M2_stride_y_tile, M2_length_y_tile);
                }
                if (i >= 2 && p == 0)
                    snrt_dma_start_1d(ptr_z_l3 + (i - 2) * M2_stride_z_tile, ptr_z_tile[buf], M2_length_z_tile);
                if (i >= 2 && p == 1)
                    snrt_dma_start_1d(ptr_y_l3 + (i - 2) * M2_stride_y_tile, ptr_y_tile[buf], M2_length_y_tile);
            }

            // Stage II: launch tile i-1
            if (i >= 1 && i <= nb_tiles && snrt_global_core_idx() == 0) {
                uint32_t t = i - 1;
                uint32_t mode;
                if (p == 0) mode = M3_OSGEMM;
                else if (p == 1) mode = M27_SUC_ONLY;
                else if (t + 1 < nb_tiles) mode = M5_ISGEMM_NO_REQUANT;  // psum accumulates across tiles
                else mode = M4_ISGEMM;                                    // last tile: requant

                write_csr(MODE, mode);
                _set_streamer_start();
                _set_simbacore_start();
                if (p == 1) write_csr(DELAYED_START_READER_10, 1);  // z tile already in TCDM: release at once
                if (p == 2) write_csr(DELAYED_START_READER_11, 1);  // y tile already in TCDM
                write_csr(STREAMER_START_CSR, 0);
                write_csr(SIMBACORE_START, 0);
                write_csr(DELAYED_START_READER_10, 0);
                write_csr(DELAYED_START_READER_11, 0);

                // Next tile's streamer program (latched at its START) while HW computes.
                if (t + 1 < nb_tiles)
                    set_p2_tile(p, t + 1, ptr_oscore_weight_P2, ptr_dt_weight_1, ptr_dt_weight_2, ptr_dt_bias, ptr_A,
                                ptr_D, ptr_iscore_weight_P2, ptr_x_tile, ptr_z_tile, ptr_y_tile);

                while (read_csr(SIMBACORE_BUSY));
                while (read_csr(STREAMER_BUSY_CSR));
                asm volatile("fence" ::: "memory");
                simbacore_cycles_pass[p] += read_simbacore_perf_counter();
            }

            if (snrt_is_dm_core()) snrt_dma_wait_all();
            snrt_cluster_hw_barrier();
        }
    }

    // --- Verification ---
    if (snrt_global_core_idx() == 0) printf("[%u cc] P2 done, starting verification\n", snrt_mcycle());

    if (snrt_global_core_idx() == 0) {
        uint32_t end_cycles = snrt_mcycle();
        uint32_t simbacore_cycles_phase2 = simbacore_cycles_pass[0] + simbacore_cycles_pass[1] + simbacore_cycles_pass[2];
        printf("[%d cc] Simbacore Phase1 (sum over tiles): %u cycles\n", end_cycles, simbacore_cycles_phase1);
        printf("[%d cc] Simbacore Phase2 (sum over tiles): %u cycles\n", end_cycles, simbacore_cycles_phase2);
        printf("[%d cc] Simbacore Phase2 passes: osCore %u, switchCore+SUC %u, isCore %u cycles\n", end_cycles,
               simbacore_cycles_pass[0], simbacore_cycles_pass[1], simbacore_cycles_pass[2]);
        printf("[%d cc] Simbacore elapsed time: %u cycles\n", end_cycles,
               simbacore_cycles_phase1 + simbacore_cycles_phase2);
        printf("[%d cc] Snitch elapsed time: %u cycles\n", end_cycles, end_cycles - start_cycles);
        printf("DMA latency hiding: P1=%s\n", _p1_dma_done < _p1_compute_done ? "ok" : "STALL");

        // P1 outputs (inputs to P2/SUC) — checking these first isolates whether bad y
        // is caused by bad x (= conv_out) or bad dt+BC (= iscore_out_P1) rather than a SUC bug.
        err += check_result_sample(ptr_conv_out_l3, M1_conv_out, M1_test_samples_conv_out,  //
                                   nb_test_samples, "P1 conv_out (= P2 x, from L3)");
        err += check_result_sample_swz(ptr_iscore_out_P1, M1_iscore_out, M1_test_samples_iscore_out,
                                       M1_test_samples_iscore_out_swz, nb_test_samples, "P1 iscore_out (= P2 dt+BC)");

        // z and y now live in L3 (P2 spills them per-tile). check_result_sample reads via
        // AXI directly from L3 — slow per-byte, but only 25 samples, so cost is negligible.
        err += check_result_sample(ptr_z_l3, M2_oscore_expected, M2_test_samples_z,  //
                                   nb_test_samples, "z (osCore out)");
        err += check_result_sample(ptr_y_l3, M2_suc_expected, M2_test_samples_y,  //
                                   nb_test_samples, "SUC y");
        err += check_result_sample((uint8_t*)ptr_iscore_out_P2, M2_iscore_expected,  //
                                   M2_test_samples_iscore_out, nb_test_samples, "iscore_out");

        printf("Test Phase1+Phase2 tiled unfused: seqLen=%d, dModel=%d, dInner=%d, nb_tiles=%d\n",  //
               seqLen, dModel, dInner, nb_tiles);
        // Checks: conv_out, iscore_out_P1, z, y, iscore_out_P2 = 5 * nb_test_samples.
        printf("%s: %u/%d errors.\n", err ? "FAIL" : "PASS", err, 5 * nb_test_samples);
    }

    snrt_cluster_hw_barrier();
    return err;
}

int main() {
    int err = test_phase1_and_2();
    return err;
}
