// Copyright 2025 KU Leuven.
// Not released under license. All rights reserved.
//
// Author: Robin Geens <robin.geens@kuleuven.be>
//
// Tiled 2-way partitioned EinFFT: Phase A dModel-tiled with ping-pong DMA/compute overlap,
// Phase B K-tiled into the full psum. See docs/dataflow/05_fft.md "fft-tiled".

#include "../data/data.h"
#include "snax-simbacore-lib.h"

static inline uint32_t align64(uint32_t x) { return (x + 63u) & ~63u; }

int test() {
    int err = 0;

    // ---------- L3 buffers --------------------------------------------------
    static uint8_t* ptr_hadamard_reordered_l3 = NULL;
    if (snrt_global_core_idx() == 0) {
        (void)snrt_l3alloc(16 * 1024);
        ptr_hadamard_reordered_l3 = (uint8_t*)snrt_l3alloc(M6_length_hadamard_reordered);
    }
    snrt_cluster_hw_barrier();

    // ---------- TCDM layout (modes from data/memory_model.py) -------------------
    // direct: the CMul writes the re half of hadamard_reordered in place into Phase B's K-tile
    // slot and the im half into its own region; resident: that region stays clear of the psum.
    uint8_t* ptr_weight1        = (uint8_t*)snrt_l1_next();
    uint8_t* ptr_weight2        = ptr_weight1 + align64(M6_length_weight1);
    uint8_t* ptr_twiddles_tiled = ptr_weight2 + align64(M6_length_weight2);
    uint8_t* ptr_zero           = ptr_twiddles_tiled + align64(M6_length_twiddles_tiled_total);  // 64 B
    uint8_t* ptr_work_base      = ptr_zero + 64;

    const uint32_t half   = M6_length_hadamard_reordered / 2;
    uint8_t* ptr_slot     = ptr_work_base;
    uint8_t* ptr_im       = ptr_slot + align64(M6_length_hadamard_reordered_ktile);  // resident only
    uint8_t* ptr_partition2_out = M6_resident ? ptr_im + align64(half) : ptr_im;

    uint8_t* ptr_in_tile[2];
    uint8_t* ptr_had_reord_a_tile[2];  // fallback only
    ptr_in_tile[0]          = M6_direct ? ptr_partition2_out : ptr_work_base;
    ptr_in_tile[1]          = ptr_in_tile[0] + align64(M6_length_in_tile);
    uint8_t* ptr_p1_slot    = ptr_in_tile[1] + align64(M6_length_in_tile);
    ptr_had_reord_a_tile[0] = ptr_p1_slot + align64(M6_p1_slot_bytes);
    ptr_had_reord_a_tile[1] = ptr_had_reord_a_tile[0] + align64(M6_length_hadamard_reordered_tile);
    if (M6_direct && !M6_resident) ptr_im = ptr_had_reord_a_tile[0];
    // Fallback: K-tile 0 loads behind Phase A's last spill when its slot stays below the
    // had_reord tiles.
    const bool ktile0_early = ptr_slot + M6_length_hadamard_reordered_ktile <= ptr_had_reord_a_tile[0];
    uint32_t start_cycles   = 0;

    if (snrt_global_core_idx() == 0) {
        printf("\nFFT tiled: L=%d D=%d L1=%d L2=%d nb_tiles=%d nb_tiles_B=%d direct=%d resident=%d\n", seqLen, dModel,
               L1, L2, nb_tiles, M6_nb_tiles_B, M6_direct, M6_resident);
        printf("Expected L1 TCDM usage: %u B (%u KiB)\n", (uint32_t)L1_TCDM_PEAK_BYTES,
               (uint32_t)(L1_TCDM_PEAK_BYTES / 1024));
        init_cycle_counter();
        start_cycles = snrt_mcycle();
    }

    // Always-live small inputs: weights, twiddles and the zero block every accumulation opens from.
    if (snrt_is_dm_core()) {
        snrt_dma_start_1d(ptr_weight1, M6_dft_weight1, M6_length_weight1);
        snrt_dma_start_1d(ptr_weight2, M6_dft_weight2, M6_length_weight2);
        snrt_dma_start_1d(ptr_twiddles_tiled, M6_twiddles, M6_length_twiddles);
        simba_dma_fill_zero(ptr_zero, 64);
        snrt_dma_wait_all();
    }
    snrt_cluster_hw_barrier();

    uint32_t phaseA_end_cycles       = 0;
    uint32_t simbacore_cycles_phaseA = 0;
    uint32_t simbacore_cycles_phaseB = 0;

#define R13_FROM_ZERO()                                        \
    do {                                                       \
        write_csr(BASE_PTR_READER_13_LOW, (uint32_t)ptr_zero); \
        write_csr(T_STRIDE_BASE_READER_13 + 0, 0);             \
    } while (0)
// The library setter programs R13 and W3 from one descriptor; a truncated W3 keeps R13's own.
#define R13_BOUNDS(N)                                               \
    do {                                                            \
        write_csr(T_BOUND_BASE_READER_13 + 0, M6_R13_##N##_tb[0]);  \
        write_csr(T_BOUND_BASE_READER_13 + 1, M6_R13_##N##_tb[1]);  \
        write_csr(T_STRIDE_BASE_READER_13 + 1, M6_R13_##N##_ts[1]); \
    } while (0)
// Partition-1 K-step C of the tile in slot BUF: the first reads its psum from the zero block,
// the last requantises behind the psum.
#define CFG_P1(BUF, C)                                                                                             \
    do {                                                                                                           \
        uint8_t* w  = ptr_weight1 + (C) * M6_weight1_kmacro_bytes;                                                 \
        uint8_t* in = ptr_in_tile[BUF] + (C) * M6_in_kmacro_bytes;                                                 \
        if ((C) + 1 == M6_K_1) {                                                                                   \
            set_isgemm_streamer_csr((uint32_t)w, M6_R11_1_ss, M6_R11_1_tb, M6_R11_1_ts, (uint32_t)in, M6_R12_1_ss, \
                                    M6_R12_1_tb, M6_R12_1_ts, (uint32_t)(ptr_p1_slot + M6_p1_out_off),             \
                                    M6_W3_1F_ss, M6_W3_1F_tb, M6_W3_1F_ts);                                        \
            write_csr(BASE_PTR_READER_13_LOW, (uint32_t)ptr_p1_slot);                                              \
            R13_BOUNDS(1);                                                                                         \
        } else {                                                                                                   \
            set_isgemm_streamer_csr((uint32_t)w, M6_R11_1_ss, M6_R11_1_tb, M6_R11_1_ts, (uint32_t)in, M6_R12_1_ss, \
                                    M6_R12_1_tb, M6_R12_1_ts, (uint32_t)ptr_p1_slot, M6_W3_1_ss, M6_W3_1_tb,       \
                                    M6_W3_1_ts);                                                                   \
        }                                                                                                          \
        if ((C) == 0) R13_FROM_ZERO();                                                                             \
    } while (0)
// Partition-2 K-step K into the full psum: the first reads its psum from the zero block, the
// last requantises. K-steps live in the K-tile slot (ring) or, resident, in the im region.
#define CFG_P2(K)                                                                                             \
    do {                                                                                                      \
        uint8_t* w = ptr_weight2 + (K) * M6_weight2_kmacro_bytes;                                             \
        uint8_t* b = M6_resident && (K) >= M6_K_2_t ? ptr_im + ((K) - M6_K_2_t) * M6_had_reord_kmacro_bytes   \
                                                    : ptr_slot + ((K) % M6_K_2_t) * M6_had_reord_kmacro_bytes; \
        if ((K) + 1 == M6_K_2) {                                                                              \
            set_isgemm_streamer_csr((uint32_t)w, M6_R11_3H_ss, M6_R11_3H_tb, M6_R11_3H_ts, (uint32_t)b,       \
                                    M6_R12_3H_ss, M6_R12_3H_tb, M6_R12_3H_ts, (uint32_t)ptr_partition2_out,   \
                                    M6_W3_3F_ss, M6_W3_3F_tb, M6_W3_3F_ts);                                   \
            R13_BOUNDS(3H);                                                                                   \
        } else {                                                                                              \
            set_isgemm_streamer_csr((uint32_t)w, M6_R11_3H_ss, M6_R11_3H_tb, M6_R11_3H_ts, (uint32_t)b,       \
                                    M6_R12_3H_ss, M6_R12_3H_tb, M6_R12_3H_ts, (uint32_t)ptr_partition2_out,   \
                                    M6_W3_3H_ss, M6_W3_3H_tb, M6_W3_3H_ts);                                   \
        }                                                                                                     \
        if ((K) == 0) R13_FROM_ZERO();                                                                        \
    } while (0)
// Bounds of the SIMD streamer program: the CMul's own, or a W3-only drain of the stale zero
// beats a truncated requantising launch leaves behind.
#define SIMD_BOUNDS(R7, R13, W0, W1, W2, W3, WS)   \
    do {                                           \
        write_csr(T_BOUND_BASE_READER_7 + 0, R7);  \
        write_csr(T_BOUND_BASE_READER_13 + 0, R13); \
        write_csr(T_BOUND_BASE_WRITER_3 + 0, W0);  \
        write_csr(T_BOUND_BASE_WRITER_3 + 1, W1);  \
        write_csr(T_BOUND_BASE_WRITER_3 + 2, W2);  \
        write_csr(T_BOUND_BASE_WRITER_3 + 3, W3);  \
        write_csr(T_STRIDE_BASE_WRITER_3 + 0, WS); \
    } while (0)
// A start CSR fires on the write and holds the write until the unit is idle.
#define START_GEMM()                               \
    do {                                           \
        _set_streamer_start();                     \
        _set_simbacore_start();                    \
        write_csr(DELAYED_START_READER_11, 1);     \
    } while (0)
// SIMD starts core first: behind a truncated launch that resets the core's zero padder so W3
// takes the stale beats through the SIMD output path.
#define START_SIMD()             \
    do {                         \
        _set_simbacore_start();  \
        _set_streamer_start();   \
    } while (0)
#define WAIT_CORE(ACC)                           \
    do {                                         \
        while (read_csr(SIMBACORE_BUSY));        \
        ACC += read_simbacore_perf_counter();    \
    } while (0)
#define WAIT_STREAMER() while (read_csr(STREAMER_BUSY_CSR))

    // ========================================================================
    // Phase A: partition1 + hadamard + reorder per dModel tile.
    // Pipeline: DMA load(i) || compute(i-1) || DMA spill(i-2).
    // ========================================================================
    const uint32_t nb_iter = nb_tiles + (M6_resident ? 1 : 2);
    for (uint32_t i = 0; i < nb_iter; i++) {
        int buf = i & 1;

        if (snrt_is_dm_core()) {
            if (i >= 2 && !M6_resident) {
                // The tile holds each k2-group's [d][m] blocks contiguously (flattenB order), so
                // one chunk per k2-group lands at (k2g, d0) of the L3 copy. direct: only the im
                // half leaves TCDM, from its final layout.
                uint32_t spill_tile = i - 2;
                uint8_t* tile_re    = ptr_had_reord_a_tile[spill_tile & 1];
                uint8_t* tile_im    = tile_re + M6_length_hadamard_reordered_tile_re;
                uint32_t d0         = spill_tile * M6_dModel_tile;
                for (uint32_t k2g = 0; k2g < M6_nk_2; k2g++) {
                    uint32_t dst = k2g * M6_spill_l3_kstride + d0 * L1 * seqLenUnroll;
                    if (M6_direct) {
                        snrt_dma_start_1d(ptr_hadamard_reordered_l3 + half + dst, ptr_im + dst, M6_spill_chunk);
                    } else {
                        snrt_dma_start_1d(ptr_hadamard_reordered_l3 + dst, tile_re + k2g * M6_spill_chunk,
                                          M6_spill_chunk);
                        snrt_dma_start_1d(ptr_hadamard_reordered_l3 + half + dst, tile_im + k2g * M6_spill_chunk,
                                          M6_spill_chunk);
                    }
                }
            }
            if (i == nb_tiles + 1 && ktile0_early && !M6_direct)
                snrt_dma_start_1d(ptr_slot, ptr_hadamard_reordered_l3, M6_length_hadamard_reordered_ktile);

            if (i < nb_tiles) {
                // dft_in is global K-tile-major; a Phase A tile is a dModel-block of every K-tile,
                // gathered into a per-tile K-tile-major slot (one chunk per K-tile).
                uint32_t n_ktile   = L1 / 16;
                uint32_t per_ktile = M6_length_in_tile / n_ktile;
                snrt_dma_start_2d(ptr_in_tile[buf], M6_dft_in + i * per_ktile, per_ktile, per_ktile,
                                  M6_length_in / n_ktile, n_ktile);
            }
            snrt_dma_wait_all();
        }

        if (i >= 1 && i <= nb_tiles && snrt_global_core_idx() == 0) {
            uint32_t tile = i - 1;
            int cbuf      = tile & 1;

            // ---- partition1 (IS-core), one K-step per launch; each program is written during
            //      the previous launch (the streamer latches it at start) ----
            if (tile == 0) CFG_P1(0, 0);
            for (uint32_t c = 0; c < M6_K_1; c++) {
                bool last = c + 1 == M6_K_1;
                set_simbacore_csr(last ? M7_ISGEMM_SQ_TRANSPOSE : M30_ISGEMM_SQ_NO_REQUANT, 2 * L1, 1, dInnerUnroll, 1,
                                  M6_N_1_tile);
                START_GEMM();
                if (!last) {
                    CFG_P1(cbuf, c + 1);
                } else {
                    // CMul program with the drain's bounds. direct: re goes in place into the
                    // K-tile slot, im into the im region.
                    uint8_t* re = M6_direct ? ptr_slot + tile * M6_dModel_tile * L1 * seqLenUnroll
                                            : ptr_had_reord_a_tile[cbuf];
                    set_simd_streamer_csr((uint32_t)(ptr_p1_slot + M6_p1_out_off), M6_R7_2_ss, M6_R7_2_tb,
                                          M6_R7_2_ts, (uint32_t)ptr_twiddles_tiled, M6_R13_2_ss, M6_R13_2_tb,
                                          M6_R13_2_ts, (uint32_t)re, M6_W3_2_ss, M6_W3_2_tb, M6_W3_2_ts);
                    if (M6_direct) write_csr(S_STRIDE_BASE_WRITER_3 + 1, (uint32_t)(ptr_im - ptr_slot));
                    SIMD_BOUNDS(0, 0, M6_stale_beats, 1, 1, 1, 16);
                }
                WAIT_CORE(simbacore_cycles_phaseA);
            }
            WAIT_STREAMER();
            asm volatile("fence" ::: "memory");

            // ---- drain the stale beats into the reorder cells the CMul overwrites next ----
            set_simbacore_csr(M20_SIMD_CMUL_FP8, 0, 0, 0, 0, 0);
            START_SIMD();
            SIMD_BOUNDS(M6_R7_2_tb[0], M6_R13_2_tb[0], M6_W3_2_tb[0], M6_W3_2_tb[1], M6_W3_2_tb[2], M6_W3_2_tb[3],
                        M6_W3_2_ts[0]);

            // ---- hadamard CMul + fused re/im reorder ----
            START_SIMD();
            if (tile < nb_tiles - 1)
                CFG_P1((tile + 1) & 1, 0);
            else
                CFG_P2(0);
            WAIT_CORE(simbacore_cycles_phaseA);
            WAIT_STREAMER();
        }
        snrt_cluster_hw_barrier();
    }

    if (snrt_global_core_idx() == 0) {
        phaseA_end_cycles = snrt_mcycle();
    }

    // ========================================================================
    // Phase B: partition 2 into the full psum, one K-step per launch. The K-tile slot is a ring
    // of K_2_t K-steps: step k sits in cell k % K_2_t and loads once launch k - K_2_t is done.
    // ========================================================================
    for (uint32_t k = 0; k < M6_K_2; k++) {
        if (!M6_resident) {
            if (snrt_is_dm_core()) {
                if (k == 0 && !M6_direct && !ktile0_early)
                    snrt_dma_start_1d(ptr_slot, ptr_hadamard_reordered_l3, M6_length_hadamard_reordered_ktile);
                if (k >= 1 && M6_K_2_t == 1)
                    snrt_dma_start_1d(ptr_slot, ptr_hadamard_reordered_l3 + k * M6_had_reord_kmacro_bytes,
                                      M6_had_reord_kmacro_bytes);
                snrt_dma_wait_all();
            }
            snrt_cluster_hw_barrier();  // K-step k loaded
        }

        if (snrt_global_core_idx() == 0) {
            bool last = k + 1 == M6_K_2;
            set_simbacore_csr(last ? M6_ISGEMM_SQ : M30_ISGEMM_SQ_NO_REQUANT, 2 * L2, 1, dInnerUnroll, 1, dModel * L1);
            START_GEMM();
            if (!last) {
                CFG_P2(k + 1);
            } else {
                // W3-only program draining the stale beats into the dead K-tile slot.
                set_simd_streamer_csr(0, M6_R7_2_ss, M6_R7_2_tb, M6_R7_2_ts, 0, M6_R13_2_ss, M6_R13_2_tb,
                                      M6_R13_2_ts, (uint32_t)ptr_slot, M6_W3_3H_ss, M6_W3_3H_tb, M6_W3_3H_ts);
                SIMD_BOUNDS(0, 0, M6_stale_beats, 1, 1, 1, 32);
            }
            WAIT_CORE(simbacore_cycles_phaseB);
            if (last) {
                WAIT_STREAMER();
                set_simbacore_csr(M20_SIMD_CMUL_FP8, 0, 0, 0, 0, 0);
                START_SIMD();
                while (read_csr(SIMBACORE_BUSY));
                WAIT_STREAMER();
            }
        }
        if (!M6_resident) {
            uint32_t j = k + M6_K_2_t - 1;  // next K-step whose ring cell is free
            if (snrt_is_dm_core() && M6_K_2_t > 1 && k >= 1 && j < M6_K_2) {
                snrt_dma_start_1d(ptr_slot + (j % M6_K_2_t) * M6_had_reord_kmacro_bytes,
                                  ptr_hadamard_reordered_l3 + j * M6_had_reord_kmacro_bytes,
                                  M6_had_reord_kmacro_bytes);
                snrt_dma_wait_all();
            }
            snrt_cluster_hw_barrier();  // K-step k consumed
        }
    }
#undef R13_FROM_ZERO
#undef R13_BOUNDS
#undef CFG_P1
#undef CFG_P2
#undef SIMD_BOUNDS
#undef START_GEMM
#undef START_SIMD
#undef WAIT_CORE
#undef WAIT_STREAMER

    // --- Verification ---
    if (snrt_global_core_idx() == 0) {
        uint32_t end_cycles = snrt_mcycle();
        printf("[%d cc] Simbacore elapsed time: %u cycles\n", end_cycles,
               simbacore_cycles_phaseA + simbacore_cycles_phaseB);
        printf("[%d cc] Simbacore Phase A (sum over tiles, 2 steps each): %u cycles\n", end_cycles,
               simbacore_cycles_phaseA);
        printf("[%d cc] Simbacore Phase B (sum over tiles): %u cycles\n", end_cycles, simbacore_cycles_phaseB);
        printf("[%d cc] Snitch elapsed time: %u cycles\n", end_cycles, end_cycles - start_cycles);
        printf("  Phase A wall: %u cc (compute %u)  Phase B wall: %u cc (compute %u)\n",
               phaseA_end_cycles - start_cycles, simbacore_cycles_phaseA, end_cycles - phaseA_end_cycles,
               simbacore_cycles_phaseB);

        // direct: the re half of hadamard_reordered never reaches L3.
        if (!M6_direct)
            err += check_result_sample(ptr_hadamard_reordered_l3, M6_hadamard_reordered, M6_test_samples_expected,
                                       nb_test_samples, "hadamard_reordered (L3)");
        err += check_result_sample(ptr_partition2_out, M6_partition2_expected, M6_test_samples_expected,
                                   nb_test_samples, "partition2_out (TCDM)");

        printf("Test FFT tiled (Phase A L2-tiled, Phase B K-tiled): (%d x %d), nb_tiles=%d/%d\n", seqLen, dModel,
               nb_tiles, M6_nb_tiles_B);
        printf("%s: %u/%d errors.\n", err ? "FAIL" : "PASS", err, (M6_direct ? 1 : 2) * nb_test_samples);
    }

    snrt_cluster_hw_barrier();
    return err;
}

int main() { return test(); }
