// Copyright 2025 KU Leuven.
// Not released under license. All rights reserved.
//
// Sequence-tiled Mamba Phase 2 with SSM state carry, followed by the output projection.
// See docs/dataflow/15_p2_carry.md.

#include "helper.c"
#include "snax-simbacore-lib.h"

// Tiles are counted over all channel slices: tile t = L-tile t % M2_NB_L_TILES of slice t / M2_NB_L_TILES.

// DM core: load `bytes` into a buffer that occupies `row` bytes of every 256 B TCDM row.
static inline void load_rows(uint8_t* dst, const uint8_t* src, uint32_t bytes, uint32_t row) {
    if (row == 256u)
        snrt_dma_start_1d(dst, src, bytes);
    else
        snrt_dma_start_2d(dst, src, row, 256u, row, bytes / row);
}

// DM core: load the osCore weight of channel slice `c`.
static inline void load_os_weight(uint32_t c, uint8_t* os_weight) {
    load_rows(os_weight, M2_oscore_weight + c * M2_stride_oscore_weight_tile, M2_length_oscore_weight_tile,
              M2_row_oscore_weight);
}

// DM core: load the switchCore weights and the SUC A and D of channel slice `c`.
static inline void load_suc_weights(uint32_t c, uint8_t* dt_w1, uint8_t* dt_w2, uint8_t* dt_bias, uint8_t* A,
                                    uint8_t* D) {
    snrt_dma_start_1d(dt_w1, M2_dt_weight_1 + c * M2_stride_dt_weight_1_tile, M2_length_dt_weight_1_tile);
    snrt_dma_start_1d(dt_w2, M2_dt_weight_2 + c * M2_stride_dt_weight_2_tile, M2_length_dt_weight_2_tile);
    snrt_dma_start_1d(dt_bias, M2_dt_bias + c * M2_stride_dt_bias_tile, M2_length_dt_bias_tile);
    load_rows(A, M2_suc_A + c * M2_stride_A_tile, M2_length_A_tile, M2_row_A);
    snrt_dma_start_1d(D, M2_suc_D + c * M2_stride_D_tile, M2_length_D_tile);
}

// DM core: gather the dt and BC windows of tile `t`, which are interleaved in dt_BC, into their slots.
static inline void gather_dt_bc(uint32_t t, uint8_t* dt_s, uint8_t* bc_s) {
    const uint8_t* src = M2_dt_BC + (t % M2_NB_L_TILES) * M2_BC_windows_per_l_tile * M2_dtBC_window_src_stride;
    if (M2_row_BC == 256u) {
        snrt_dma_start_2d(dt_s, src, M2_dt_pack_window_bytes, M2_dt_pack_window_bytes, M2_dtBC_window_src_stride,
                          M2_BC_windows_per_l_tile);
        snrt_dma_start_2d(bc_s, src + M2_BC_l3_offset, M2_BC_window_bytes, M2_BC_window_bytes,
                          M2_dtBC_window_src_stride, M2_BC_windows_per_l_tile);
        return;
    }
    for (uint32_t w = 0; w < M2_BC_windows_per_l_tile; w++) {
        load_rows(dt_s, src, M2_dt_pack_window_bytes, M2_row_dt);
        load_rows(bc_s, src + M2_BC_l3_offset, M2_BC_window_bytes, M2_row_BC);
        dt_s += M2_dt_pack_window_bytes / M2_row_dt * 256u;
        bc_s += M2_BC_window_bytes / M2_row_BC * 256u;
        src += M2_dtBC_window_src_stride;
    }
}

// L3 byte offset of tile `t` in a full convFormat tensor.
static inline uint32_t conv_tile_offset(uint32_t t) {
    return (t / M2_NB_L_TILES) * M2_stride_x_tile + (t % M2_NB_L_TILES) * M2_conv_l_tile_l3_offset;
}

// DM core: gather a convFormat tile from the full tensor in L3.
static inline void gather_conv_tile(uint32_t t, uint8_t* dst, const uint8_t* src_l3) {
    snrt_dma_start_2d(dst, src_l3 + conv_tile_offset(t), M2_conv_tcdm_colblock_stride, M2_conv_tcdm_colblock_stride,
                      M2_conv_l3_colblock_stride, M2_conv_colblock_count);
}

// DM core: spill a convFormat tile to the full tensor in L3.
static inline void spill_conv_tile(uint32_t t, const uint8_t* src, uint8_t* dst_l3) {
    snrt_dma_start_2d(dst_l3 + conv_tile_offset(t), src, M2_conv_tcdm_colblock_stride, M2_conv_l3_colblock_stride,
                      M2_conv_tcdm_colblock_stride, M2_conv_colblock_count);
}

// Full streamer program, written once. set_launch() then switches slots and ports per launch.
static inline void set_streamer_p2_carry(uint32_t p_oi, uint32_t p_ow, uint32_t p_dt, uint32_t p_dw1, uint32_t p_dw2,
                                         uint32_t p_db, uint32_t p_A, uint32_t p_BC, uint32_t p_D, uint32_t p_x,
                                         uint32_t p_z, uint32_t p_y, uint32_t p_state) {
    set_streamer_csr(p_oi, M2_R0_ss, M2_R0_lt_tb, M2_R0_lt_ts, M2_R0_en,      // R0 osCore in
                     p_ow, M2_R1_ss, M2_R1_lt_tb, M2_R1_lt_ts, M2_R1_en,      // R1 osCore weight
                     p_dt, M2_R2_ss, M2_R2_lt_tb, M2_R2_lt_ts, M2_R2_en,      // R2 switchCore in (dt)
                     p_dw1, M2_R3_ss, M2_R3_tb, M2_R3_ts, M2_R3_en,           // R3 switchCore weight 1
                     p_db, M2_R4_ss, M2_R4_tb, M2_R4_ts, M2_R4_en,            // R4 switchCore bias
                     p_dw2, M2_R5_ss, M2_R5_tb, M2_R5_ts, M2_R5_en,           // R5 switchCore weight 2
                     p_A, M2_R6_ss, M2_R6_lt_tb, M2_R6_lt_ts, M2_R6_en,       // R6 SUC A
                     p_BC, M2_R7_lt_ss, M2_R7_lt_tb, M2_R7_lt_ts, M2_R7_en,   // R7 SUC BC
                     p_D, M2_R8_ss, M2_R8_tb, M2_R8_ts, M2_R8_en,             // R8 SUC D
                     p_x, M2_R9_ss, M2_R9_lt_tb, M2_R9_lt_ts, M2_R9_en,       // R9 SUC x (convFormat)
                     p_z, M2_R10_ss, M2_R10_lt_tb, M2_R10_lt_ts, M2_R10_en,   // R10 SUC z (= osCore out, convFormat)
                     (uint32_t)0, 0, 0, 0, 0,                                 // R11 (disabled)
                     (uint32_t)0, 0, 0, 0, 0,                                 // R12 (disabled)
                     p_state, M2_R13_state_ss, M2_R13_lt_tb, M2_R13_lt_ts, true,  // R13 SUC state in

                     p_z, M2_W0_ss, M2_W0_lt_tb, M2_W0_lt_ts, M2_W0_en,               // W0 osCore out (z)
                     (uint32_t)0, 0, 0, 0, 0,                                         // W1 (disabled)
                     p_y, M2_W2_ss, M2_W2_lt_tb, M2_W2_lt_ts, M2_W2_en,               // W2 SUC y out (convFormat)
                     p_state, M2_W3_state_ss, M2_W3_lt_tb, M2_W3_lt_ts, true);        // W3 SUC state out
}

// Streamer program of launch l: osCore tile l, switchCore+SUC tile l-1. A port is off when its temporal bound is 0.
// Returns the MODE word of the launch.
static uint32_t set_launch(uint32_t l, uint8_t* const* oi, uint8_t* const* dt, uint8_t* const* bc, uint8_t* const* x,
                           uint8_t* const* z, uint8_t* const* y) {
    // State bits of the mode word, to OR onto the other modes
    const uint32_t state_save_bit = M34_SUC_ONLY_STATE_SAVE ^ M27_SUC_ONLY;
    const uint32_t state_load_bit = M36_SUC_ONLY_STATE_LOAD ^ M27_SUC_ONLY;

    const bool os_on  = l < nb_tiles * M2_NB_L_TILES;
    const bool suc_on = l >= 1u;
    const int o       = l & 1;                              // tile l slot
    const int s       = (l + 1) & 1;                        // tile l-1 slot
    const uint32_t lt = (l - 1u) % M2_NB_L_TILES;           // tile l-1 L-tile
    const bool load   = suc_on && lt > 0u;                  // state load: not a slice's first L-tile
    const bool save   = suc_on && lt + 1u < M2_NB_L_TILES;  // state save: not a slice's last L-tile

    write_csr(BASE_PTR_READER_0_LOW, (uint32_t)oi[o]);
    write_csr(BASE_PTR_WRITER_0_LOW, (uint32_t)z[o]);
    write_csr(T_BOUND_BASE_READER_0, os_on ? M2_R0_lt_tb[0] : 0);
    write_csr(T_BOUND_BASE_READER_1, os_on ? M2_R1_lt_tb[0] : 0);
    write_csr(T_BOUND_BASE_WRITER_0, os_on ? M2_W0_lt_tb[0] : 0);

    write_csr(BASE_PTR_READER_2_LOW, (uint32_t)dt[s]);
    write_csr(BASE_PTR_READER_7_LOW, (uint32_t)bc[s]);
    write_csr(BASE_PTR_READER_9_LOW, (uint32_t)x[s]);
    write_csr(BASE_PTR_READER_10_LOW, (uint32_t)z[s]);
    write_csr(BASE_PTR_WRITER_2_LOW, (uint32_t)y[s]);
    write_csr(T_BOUND_BASE_READER_2, suc_on ? M2_R2_lt_tb[0] : 0);
    write_csr(T_BOUND_BASE_READER_3, suc_on ? M2_R3_tb[0] : 0);
    write_csr(T_BOUND_BASE_READER_4, suc_on ? M2_R4_tb[0] : 0);
    write_csr(T_BOUND_BASE_READER_5, suc_on ? M2_R5_tb[0] : 0);
    write_csr(T_BOUND_BASE_READER_6, suc_on ? M2_R6_lt_tb[0] : 0);
    write_csr(T_BOUND_BASE_READER_7, suc_on ? M2_R7_lt_tb[0] : 0);
    write_csr(T_BOUND_BASE_READER_8, suc_on ? M2_R8_tb[0] : 0);
    write_csr(T_BOUND_BASE_READER_9, suc_on ? M2_R9_lt_tb[0] : 0);
    write_csr(T_BOUND_BASE_READER_10, suc_on ? M2_R10_lt_tb[0] : 0);
    write_csr(T_BOUND_BASE_WRITER_2, suc_on ? M2_W2_lt_tb[0] : 0);
    write_csr(T_BOUND_BASE_READER_13, load ? M2_R13_lt_tb[0] : 0);
    write_csr(T_BOUND_BASE_WRITER_3, save ? M2_W3_lt_tb[0] : 0);

    return (!suc_on ? M3_OSGEMM : (os_on ? M33_PHASE2_NO_ISCORE : M27_SUC_ONLY)) | (load ? state_load_bit : 0) |
           (save ? state_save_bit : 0);
}

int main() {
    int err = 0;

    static uint8_t* ptr_z_l3   = NULL;
    static uint8_t* ptr_y_l3   = NULL;
    static uint8_t* ptr_out_l3 = NULL;
    if (snrt_global_core_idx() == 0) {
        (void)snrt_l3alloc(16 * 1024);
        if (out_proj) ptr_z_l3 = (uint8_t*)snrt_l3alloc(M2_length_z);
        ptr_y_l3 = (uint8_t*)snrt_l3alloc(M2_length_y);
        if (out_proj) ptr_out_l3 = (uint8_t*)snrt_l3alloc(M2_length_iscore_out);
    }
    snrt_cluster_hw_barrier();

    void* tcdm_base_ptr = snrt_l1_next();
    // Buffers at the offsets of datagen's TCDM map: one slot for those of a channel slice, two for those of a tile.
#define _SLOT(buf, s) ((uint8_t*)tcdm_base_ptr + M2_tcdm_##buf[s])
    uint8_t* ptr_dt_w1     = _SLOT(dt_weight_1, 0);
    uint8_t* ptr_dt_w2     = _SLOT(dt_weight_2, 0);
    uint8_t* ptr_dt_bias   = _SLOT(dt_bias, 0);
    uint8_t* ptr_A         = _SLOT(A, 0);
    uint8_t* ptr_D         = _SLOT(D, 0);
    uint8_t* ptr_os_weight = _SLOT(oscore_weight, 0);
    uint8_t* ptr_state     = _SLOT(state, 0);
    uint8_t* ptr_oi[2]     = {_SLOT(oscore_in, 0), _SLOT(oscore_in, 1)};
    uint8_t* ptr_dt[2]     = {_SLOT(dt, 0), _SLOT(dt, 1)};
    uint8_t* ptr_BC[2]     = {_SLOT(BC, 0), _SLOT(BC, 1)};
    uint8_t* ptr_x[2]      = {_SLOT(x, 0), _SLOT(x, 1)};
    uint8_t* ptr_z[2]      = {_SLOT(z, 0), _SLOT(z, 1)};
    uint8_t* ptr_y[2]      = {_SLOT(y, 0), _SLOT(y, 1)};
#undef _SLOT

    if (snrt_global_core_idx() == 0) init_cycle_counter();

    // Load the first channel slice's weights.
    if (snrt_is_dm_core()) {
        load_suc_weights(0, ptr_dt_w1, ptr_dt_w2, ptr_dt_bias, ptr_A, ptr_D);
        load_os_weight(0, ptr_os_weight);
        snrt_dma_wait_all();
    }
    snrt_cluster_hw_barrier();

    uint32_t start_cycles = 0, simbacore_cycles = 0, mode = 0;
    if (snrt_global_core_idx() == 0) {
        printf("\nStarting program: p2-carry (L=%d, dModel=%d, dInner=%d, slices=%u, NB=%u, L_tile=%u, dbuf)\n\n",
               seqLen, dModel, dInner, nb_tiles, M2_NB_L_TILES, M2_L_tile);
        // BC read through the XOR swizzle (2: within its half of the banks)
        if (bc_swizzle) write_csr(ADDR_REMAP_INDEX_READER_7, M2_row_BC == 256u ? 1 : 2);
        set_streamer_p2_carry((uint32_t)ptr_oi[0], (uint32_t)ptr_os_weight, (uint32_t)ptr_dt[0], (uint32_t)ptr_dt_w1,
                              (uint32_t)ptr_dt_w2, (uint32_t)ptr_dt_bias, (uint32_t)ptr_A, (uint32_t)ptr_BC[0],
                              (uint32_t)ptr_D, (uint32_t)ptr_x[0], (uint32_t)ptr_z[0], (uint32_t)ptr_y[0],
                              (uint32_t)ptr_state);
        mode = set_launch(0, ptr_oi, ptr_dt, ptr_BC, ptr_x, ptr_z, ptr_y);
        set_simbacore_csr(mode, M2_L_tile, dModel, M2_dInner_tile, dtRank, dModel);  // shape; MODE rewritten per launch
        start_cycles = snrt_mcycle();
    }

    // ---- Phase A. Iteration i: run launch i-1, while the DM core loads for launch i and spills the outputs of
    // launch i-2. ----
    const uint32_t nb_l = M2_NB_L_TILES, nb = nb_tiles * nb_l;
    uint32_t c = 1;  // next channel slice
    for (uint32_t i = 0; i < nb + 3u; i++) {
        if (snrt_is_dm_core()) {
            if (i < nb)
                load_rows(ptr_oi[i & 1u], M2_oscore_in + (i % nb_l) * M2_oscore_in_l_tile_offset,
                          M2_length_oscore_in_l_tile, M2_row_oscore_in);
            if (i >= 1u && i <= nb) {
                uint32_t t = i - 1u;
                gather_dt_bc(t, ptr_dt[t & 1u], ptr_BC[t & 1u]);
                gather_conv_tile(t, ptr_x[t & 1u], M2_suc_x);
            }
            if (out_proj && i >= 2u && i <= nb + 1u) spill_conv_tile(i - 2u, ptr_z[i & 1u], ptr_z_l3);
            if (i >= 3u) spill_conv_tile(i - 3u, ptr_y[(i - 3u) & 1u], ptr_y_l3);
        }

        if (i >= 1u && i <= nb + 1u && snrt_global_core_idx() == 0) {
            uint32_t l = i - 1u;
            write_csr(MODE, mode);
            _set_streamer_start();
            _set_simbacore_start();
            if (l >= 1u) write_csr(DELAYED_START_READER_10, 1);  // z slot complete: release at once
            write_csr(STREAMER_START_CSR, 0);
            write_csr(SIMBACORE_START, 0);
            write_csr(DELAYED_START_READER_10, 0);
            // Preload the streamer program of the next launch
            if (l < nb) mode = set_launch(l + 1u, ptr_oi, ptr_dt, ptr_BC, ptr_x, ptr_z, ptr_y);
            wait_simbacore_and_streamer();
            asm volatile("fence" ::: "memory");
            simbacore_cycles += read_simbacore_perf_counter();
        }

        if (snrt_is_dm_core()) snrt_dma_wait_all();
        snrt_cluster_hw_barrier();

        // Load the weights of the next slice: those of the osCore, and one launch later those of the switchCore and SUC
        if (c < nb_tiles && i >= c * nb_l) {
            const bool os = i == c * nb_l;
            if (snrt_is_dm_core()) {
                if (os)
                    load_os_weight(c, ptr_os_weight);
                else
                    load_suc_weights(c, ptr_dt_w1, ptr_dt_w2, ptr_dt_bias, ptr_A, ptr_D);
                snrt_dma_wait_all();
            }
            snrt_cluster_hw_barrier();
            if (!os) c++;
        }
    }
    // out_proj = 0: stop after Phase A
    if (!out_proj) {
        if (snrt_global_core_idx() == 0) {
            uint32_t end_cycles = snrt_mcycle();
            printf("[%d cc] Simbacore elapsed time: %u cycles\n", end_cycles, simbacore_cycles);
            printf("[%d cc] Snitch elapsed time: %u cycles\n", end_cycles, end_cycles - start_cycles);
            err += check_result_sample(ptr_y_l3, M2_suc_expected, M2_test_samples_y, nb_test_samples, "y (SUC)");
            printf("Test p2-carry (Phase A only): %s: %u/%d errors (L=%d, dModel=%d)\n", err ? "FAIL" : "PASS", err,
                   nb_test_samples, seqLen, dModel);
        }
        snrt_cluster_hw_barrier();
        return err;
    }
    if (snrt_global_core_idx() == 0) printf("Phase A done (z/y spilled to L3), starting out-proj (K-tiled)\n");

    // ---- Phase B: output projection, tiled along K. It reuses the TCDM space of Phase A. ----
    uint16_t* ptr_out = (uint16_t*)tcdm_base_ptr;
    uint8_t* ptr_y_kt;
    uint8_t* ptr_w_kt;
    {
#define _ALIGN64(x) ((uint8_t*)(((uintptr_t)(x) + 63u) & ~(uintptr_t)63u))
        ptr_y_kt = _ALIGN64((uint8_t*)ptr_out + M2_length_iscore_out);
        ptr_w_kt = _ALIGN64(ptr_y_kt + M2_length_op_a_tile);
#undef _ALIGN64
    }
    uint32_t outproj_bytes = (uint32_t)((ptr_w_kt + M2_length_op_b_tile) - (uint8_t*)tcdm_base_ptr);
    if (outproj_bytes > 480u * 1024u) {
        if (snrt_global_core_idx() == 0)
            printf(
                "FATAL: out-proj footprint %u B exceeds TCDM budget (L=%d, dModel=%d). Raise nb_op_k_tiles "
                "or tile the output.\n",
                outproj_bytes, seqLen, dModel);
        return 1;
    }

    if (snrt_is_dm_core()) {
        snrt_dma_start_1d((uint8_t*)ptr_out, M2_iscore_bias, M2_length_iscore_out);  // bias into the psum buffer
        snrt_dma_wait_all();
    }
    snrt_cluster_hw_barrier();

    uint32_t simbacore_cycles_outproj = 0;
    for (uint32_t kt = 0; kt < M2_NB_OP_K_TILES; kt++) {
        if (snrt_is_dm_core()) {
            snrt_dma_start_1d(ptr_y_kt, ptr_y_l3 + kt * M2_length_op_a_tile, M2_length_op_a_tile);
            snrt_dma_start_1d(ptr_w_kt, M2_iscore_weight + kt * M2_length_op_b_tile, M2_length_op_b_tile);
            snrt_dma_wait_all();
        }
        snrt_cluster_hw_barrier();
        if (snrt_global_core_idx() == 0) {
            set_isgemm_streamer_csr((uint32_t)ptr_y_kt, M2_R11_ss, M2_R11_kt_tb, M2_R11_kt_ts,  //
                                    (uint32_t)ptr_w_kt, M2_R12_ss, M2_R12_kt_tb, M2_R12_kt_ts,  //
                                    (uint32_t)ptr_out, M2_W3_ss, M2_W3_kt_tb, M2_W3_kt_ts);
            set_simbacore_csr((kt == M2_NB_OP_K_TILES - 1u) ? M4_ISGEMM : M5_ISGEMM_NO_REQUANT, seqLen, 1,
                              M2_op_dInner_tile, 1, dModel);
            start_simbacore_and_streamers(0, 0, 1, 0);  // release isCore input reader R11
            wait_simbacore_and_streamer();
            asm volatile("fence" ::: "memory");
            simbacore_cycles_outproj += read_simbacore_perf_counter();
        }
        snrt_cluster_hw_barrier();
    }

    if (snrt_is_dm_core()) {
        snrt_dma_start_1d(ptr_out_l3, (uint8_t*)ptr_out, M2_length_iscore_out);
        snrt_dma_wait_all();
    }
    snrt_cluster_hw_barrier();

    if (snrt_global_core_idx() == 0) {
        uint32_t end_cycles = snrt_mcycle();
        simbacore_cycles += simbacore_cycles_outproj;
        printf("[%d cc] Simbacore Phase A (sum over tiles): %u cycles\n", end_cycles,
               simbacore_cycles - simbacore_cycles_outproj);
        printf("[%d cc] Simbacore out-proj: %u cycles\n", end_cycles, simbacore_cycles_outproj);
        printf("[%d cc] Simbacore elapsed time: %u cycles\n", end_cycles, simbacore_cycles);
        printf("[%d cc] Snitch elapsed time: %u cycles\n", end_cycles, end_cycles - start_cycles);
        err += check_result_sample(ptr_z_l3, M2_oscore_expected, M2_test_samples_z, nb_test_samples, "z (osCore)");
        err += check_result_sample(ptr_y_l3, M2_suc_expected, M2_test_samples_y, nb_test_samples, "y (SUC)");
        err += check_result_sample((uint8_t*)ptr_out_l3, M2_iscore_expected, M2_test_samples_iscore_out,
                                   nb_test_samples, "out (projection)");
        printf("Test p2-carry: %s: %u/%d errors (L=%d, dModel=%d)\n", err ? "FAIL" : "PASS", err, 3 * nb_test_samples,
               seqLen, dModel);
    }
    snrt_cluster_hw_barrier();
    return err;
}
