// Copyright 2025 KU Leuven.
// Not released under license. All rights reserved.
//
// Author: Robin Geens <robin.geens@kuleuven.be>
//
// Tiled 3-way partitioned EinFFT (L = L1*L2*L3), outer dModel-tile + inner l3-tile loop.
// See docs/dataflow/05_fft.md "fft-3way-tiled".

#include "../data/data.h"
#include "snax-simbacore-lib.h"

static inline uint32_t align64(uint32_t x) { return (x + 63u) & ~63u; }

// --- l3-tile gathers from DRAM into contiguous tile-local buffers ---
// in_tile: per k1-tile, copy slice s / l3-tile lt's m3-block (repeat over d).
static inline void gather_in_tile(uint8_t* dst, uint32_t s, uint32_t lt) {
    for (uint32_t kt = 0; kt < M6_in_ktile_count; kt++) {
        uint8_t* src = M6_dft_in + kt * M6_in_ktile_stride + s * M6_in_slice_chunk + lt * M6_in_gather_chunk;
        snrt_dma_start_2d(dst + kt * M6_in_gather_dst_ktile, src, M6_in_gather_chunk,
                          /*dst_stride=*/M6_in_gather_chunk, /*src_stride=*/M6_in_gather_d_stride,
                          /*repeat=*/M6_dModel_slice);
    }
}
// twiddles1 (k1, j=m3*L2+m2): gather the tile's m3 j-block per k1 row.
static inline void gather_tw1(uint8_t* dst, uint32_t lt) {
    snrt_dma_start_2d(dst, M6_twiddles1 + lt * M6_tw1_gather_chunk, M6_tw1_gather_chunk,
                      /*dst_stride=*/M6_tw1_gather_chunk, /*src_stride=*/M6_tw1_gather_src_stride, /*repeat=*/L1);
}
// twiddles2 (l2, l3): gather the tile's L3t columns per l2 row.
static inline void gather_tw2(uint8_t* dst, uint32_t lt) {
    snrt_dma_start_2d(dst, M6_twiddles2 + lt * M6_tw2_gather_chunk, M6_tw2_gather_chunk,
                      /*dst_stride=*/M6_tw2_gather_chunk, /*src_stride=*/M6_tw2_gather_src_stride, /*repeat=*/L2);
}

// A launch that opens an accumulation reads its K-step-0 psum from the zero buffer and
// K-step 1 from the psum itself (R13 K-stride at temporal dim `kdim`).
#define psum_from_zero(zero, psum, kdim)                                             \
    do {                                                                             \
        write_csr(BASE_PTR_READER_13_LOW, (uint32_t)(zero));                         \
        write_csr(T_STRIDE_BASE_READER_13 + (kdim), (uint32_t)((psum) - (zero)));    \
    } while (0)

// A start CSR fires on the write and holds the write until the unit is idle, so a GEMM launch
// needs no streamer poll before it.
static inline __attribute__((always_inline)) void launch_gemm(uint32_t mode, uint32_t m, uint32_t k, uint32_t n) {
    set_simbacore_csr(mode, m, 1, k, 1, n);
    _set_streamer_start();
    _set_simbacore_start();
    write_csr(DELAYED_START_READER_11, 1);
}
// SIMD launch behind a truncated requantising GEMM: the core starts first, which resets its
// zero padder so W3 takes the stale zero beats through the SIMD output path.
static inline __attribute__((always_inline)) void launch_simd(void) {
    while (read_csr(STREAMER_BUSY_CSR));
    set_simbacore_csr(M20_SIMD_CMUL_FP8, 0, 0, 0, 0, 0);
    _set_simbacore_start();
    _set_streamer_start();
}
static inline __attribute__((always_inline)) void wait_core(uint32_t* simbacore_cycles) {
    while (read_csr(SIMBACORE_BUSY));
    *simbacore_cycles += read_simbacore_perf_counter();
}
// W3-only program that drains the stale zero beats into `scratch`.
static inline void cfg_drain(uint8_t* scratch) {
    static const int32_t ss[2] = {8, 16};
    static const int32_t tb[4] = {M6_stale_beats, 1, 1, 1};
    static const int32_t ts[4] = {32, 0, 0, 0};
    static const int32_t off[4] = {0, 0, 0, 0};
    set_simd_streamer_csr(0, ss, off, off, 0, ss, off, off, (uint32_t)scratch, ss, tb, ts);
}

int test() {
    int err = 0;

    // L3: only the assembled full-dModel output (the H2 stays on-chip).
    static uint8_t* ptr_output_l3 = NULL;
    if (snrt_global_core_idx() == 0) {
        (void)snrt_l3alloc(16 * 1024);
        ptr_output_l3 = (uint8_t*)snrt_l3alloc(M6_length_partition3_out);
    }
    snrt_cluster_hw_barrier();

    // TCDM layout: offsets from data/memory_model.py.
    uint8_t* base        = (uint8_t*)snrt_l1_next();
    uint8_t* ptr_weight1 = base;
    uint8_t* ptr_weight2 = ptr_weight1 + align64(M6_length_weight1);
    uint8_t* ptr_weight3 = ptr_weight2 + align64(M6_length_weight2);
    uint8_t* ptr_H2_full = base + M6_off_h2;
    uint8_t* ptr_zero    = base + M6_off_zero;
    uint8_t* ptr_in      = base + M6_off_in;
    uint8_t* ptr_tw1     = base + M6_off_tw1;
    uint8_t* ptr_tw2     = base + M6_off_tw2;
    uint8_t* ptr_P       = base + M6_off_p;
    uint8_t* ptr_F1      = ptr_P + M6_gemm1_out_off;
    uint8_t* ptr_F2      = ptr_P + M6_gemm2_out_off;
    uint8_t* ptr_H2c     = base + M6_off_h2c;
    uint8_t* ptr_P3      = base + M6_off_p3;
    uint8_t* ptr_P3_out  = base + M6_off_p3_out;
    uint8_t* ptr_drain   = ptr_in - 32 * (M6_stale_beats + 1);
    // The zero buffer covers partition3's first psum read only when it is slot-sized.
    const bool p3_from_zero = M6_zero_bytes >= M6_slot_size;
    const uint32_t stale    = M6_W3_2_ts[0] * M6_stale_beats;
    const uint32_t lt0      = M6_nb_l3 - 1;

    uint32_t start_cycles     = 0;
    uint32_t simbacore_cycles = 0;

    if (snrt_global_core_idx() == 0) {
        printf(
            "\nStarting program: tiled 3-way FFT (outer dModel-tile, nb_d=%d, nb_l3=%d, seqLen=%d, dModel=%d, "
            "L1=%d, L2=%d, L3=%d)\n\n",
            M6_nb_d, M6_nb_l3, seqLen, dModel, L1, L2, L3);
        printf("Expected L1 TCDM usage: %u B (%u KiB)\n", (uint32_t)L1_TCDM_PEAK_BYTES,
               (uint32_t)(L1_TCDM_PEAK_BYTES / 1024));
        init_cycle_counter();
        start_cycles = snrt_mcycle();
    }

#define R13_DIM(N, D)                                           \
    write_csr(T_BOUND_BASE_READER_13 + (D), M6_R13_##N##_tb[D]); \
    write_csr(T_STRIDE_BASE_READER_13 + (D), M6_R13_##N##_ts[D])
// The library setter programs R13 and W3 from one descriptor; R13 gets its own bounds after it.
#define CFG_GEMM(W, N, IN_, PSUM, WN)                                                                                \
    do {                                                                                                             \
        set_isgemm_streamer_csr((uint32_t)(W), M6_R11_##N##_ss, M6_R11_##N##_tb, M6_R11_##N##_ts, (uint32_t)(IN_),     \
                                M6_R12_##N##_ss, M6_R12_##N##_tb, M6_R12_##N##_ts, (uint32_t)(PSUM), M6_W3_##WN##_ss, \
                                M6_W3_##WN##_tb, M6_W3_##WN##_ts);                                                   \
        R13_DIM(N, 0);                                                                                               \
        R13_DIM(N, 1);                                                                                               \
        R13_DIM(N, 2);                                                                                               \
        R13_DIM(N, 3);                                                                                               \
    } while (0)
// gemm1 K-chunk C (in_tile -> P); the last chunk requantises into F1.
#define CFG_GEMM1(C)                                                                                    \
    do {                                                                                                \
        if ((C) + 1 == M6_nb_k1)                                                                        \
            CFG_GEMM(ptr_weight1 + (C) * M6_weight1_kchunk_bytes, 1, ptr_in + (C) * M6_in_kchunk_bytes, \
                     ptr_P, 1f);                                                                        \
        else                                                                                            \
            CFG_GEMM(ptr_weight1 + (C) * M6_weight1_kchunk_bytes, 1, ptr_in + (C) * M6_in_kchunk_bytes, \
                     ptr_P, 1);                                                                         \
        if ((C) == 0) psum_from_zero(ptr_zero, ptr_P, 2);                                               \
    } while (0)
// Partition-3 K-chunk KC (H2_full -> P3); chunks in the im region sit behind the H2 gap.
#define CFG_P3(KC)                                                                               \
    do {                                                                                         \
        uint8_t* h2 = ptr_H2_full + (KC) * M6_h2_kchunk_bytes + (2 * (KC) >= M6_nb_l3 && M6_nb_l3 > 1 ? M6_h_gap : 0); \
        if ((KC) + 1 == M6_nb_l3 && M6_p3_hidden)                                                \
            CFG_GEMM(ptr_weight3 + (KC) * M6_weight3_kchunk_bytes, 5, h2, ptr_P3, 5f);           \
        else                                                                                     \
            CFG_GEMM(ptr_weight3 + (KC) * M6_weight3_kchunk_bytes, 5, h2, ptr_P3, 5);            \
        if ((KC) == 0 && p3_from_zero) psum_from_zero(ptr_zero, ptr_P3, 1);                      \
    } while (0)
#define FINISH() wait_core(&simbacore_cycles)
// The streamer outlives the SIMD core: wait for it before the DMA core may touch its buffers.
#define FINISH_SIMD()                        \
    do {                                     \
        wait_core(&simbacore_cycles);        \
        while (read_csr(STREAMER_BUSY_CSR)); \
    } while (0)

    // Weights + zero buffer once; slice 0 inputs. Every later streamer program is written while
    // the previous launch runs (the streamer latches its config at start). l3-tiles run in
    // descending order so a cmul2's stale prefix lands in a tile block that is written later.
    if (snrt_is_dm_core()) {
        snrt_dma_start_1d(ptr_weight1, M6_dft_weight1, M6_length_weight1);
        snrt_dma_start_1d(ptr_weight2, M6_dft_weight2, M6_length_weight2);
        snrt_dma_start_1d(ptr_weight3, M6_dft_weight3, M6_length_weight3);
        simba_dma_fill_zero(ptr_zero, M6_zero_bytes);
        gather_in_tile(ptr_in, 0, lt0);
        gather_tw1(ptr_tw1, lt0);
        gather_tw2(ptr_tw2, lt0);
        snrt_dma_wait_all();
    }
    if (snrt_global_core_idx() == 0) CFG_GEMM1(0);
    snrt_cluster_hw_barrier();

    for (uint32_t s = 0; s < M6_nb_d; s++) {
        // --- stages 1-4 per l3-tile, writing the tile's [re|im] K-blocks of the full H2 ---
        for (uint32_t i = 0; i < M6_nb_l3; i++) {
            uint32_t lt = lt0 - i;
            if (snrt_global_core_idx() == 0) {
                // gemm1 (in_tile -> P -> F1), K-chunked; requant + transpose on the last chunk.
                for (uint32_t c = 0; c < M6_nb_k1; c++) {
                    bool last = c + 1 == M6_nb_k1;
                    launch_gemm(last ? M7_ISGEMM_SQ_TRANSPOSE : M30_ISGEMM_SQ_NO_REQUANT, 2 * L1,
                                L1_padded / M6_nb_k1, M6_dModel_slice * L2 * M6_l3_tile);
                    if (!last)
                        CFG_GEMM1(c + 1);
                    else
                        set_simd_streamer_csr((uint32_t)ptr_F1, M6_R7_2_ss, M6_R7_2_tb, M6_R7_2_ts,
                                              (uint32_t)ptr_tw1, M6_R13_2_ss, M6_R13_2_tb, M6_R13_2_ts,
                                              (uint32_t)(ptr_H2c - stale), M6_W3_2_ss, M6_W3_2_tb, M6_W3_2_ts);
                    FINISH();
                }
                // cmul1 (F1, tw1 -> H2c): the fused W3 split write deinterleaves re/im.
                launch_simd();
                CFG_GEMM(ptr_weight2, 3, ptr_H2c, ptr_P, 3f);
                psum_from_zero(ptr_zero, ptr_P, 2);
                FINISH_SIMD();
            }
            // Behind gemm1+cmul1: the previous slice's output scatter, or this tile's tw2.
            if (snrt_is_dm_core()) {
                if (i == 0 && s > 0 && M6_p3_hidden)
                    snrt_dma_start_2d(ptr_output_l3 + (s - 1) * M6_out_block_slice, ptr_P3_out, M6_out_block_slice,
                                      /*dst_stride=*/M6_out_block_full, /*src_stride=*/M6_out_block_slice,
                                      /*repeat=*/M6_out_nblk);
                if (i > 0) gather_tw2(ptr_tw2, lt);
                snrt_dma_wait_all();
            }
            snrt_cluster_hw_barrier();  // A: in & tw1 consumed, P3 output scattered

            if (snrt_global_core_idx() == 0) {
                // gemm2 (H2c -> P -> F2).
                launch_gemm(M7_ISGEMM_SQ_TRANSPOSE, 2 * L2, 2 * L2_padded, M6_dModel_slice * L1 * M6_l3_tile);
                set_simd_streamer_csr((uint32_t)ptr_F2, M6_R7_4_ss, M6_R7_4_tb, M6_R7_4_ts, (uint32_t)ptr_tw2,
                                      M6_R13_4_ss, M6_R13_4_tb, M6_R13_4_ts,
                                      (uint32_t)(ptr_H2_full + lt * M6_h2_half_bytes - stale), M6_W3_4_ss,
                                      M6_W3_4_tb, M6_W3_4_ts);
                FINISH();
                // cmul2 (F2, tw2 -> H2_full): fused re/im split write into the tile's K-blocks.
                launch_simd();
                if (i + 1 < M6_nb_l3)
                    CFG_GEMM1(0);
                else
                    CFG_P3(0);
                FINISH_SIMD();
                asm volatile("fence" ::: "memory");
            }
            // Behind gemm2+cmul2: prefetch the next tile's in & tw1 (dead since gemm1/cmul1).
            if (snrt_is_dm_core() && i + 1 < M6_nb_l3) {
                gather_in_tile(ptr_in, s, lt - 1);
                gather_tw1(ptr_tw1, lt - 1);
                snrt_dma_wait_all();
            }
            snrt_cluster_hw_barrier();  // C: H2_full ready; tw2 consumed
        }

        // --- partition 3: K-tile the 2*L3 contraction over nb_l3 chunks from the TCDM H2,
        //     accumulating NO_REQUANT and requantising on the last. ---
        if (!p3_from_zero) {
            if (snrt_is_dm_core()) {
                simba_dma_fill_zero(ptr_P3, M6_slot_size);
                snrt_dma_wait_all();
            }
            snrt_cluster_hw_barrier();
        }
        if (snrt_global_core_idx() == 0) {
            for (uint32_t kc = 0; kc < M6_nb_l3; kc++) {
                bool last = kc + 1 == M6_nb_l3;
                launch_gemm(last ? M6_ISGEMM_SQ : M30_ISGEMM_SQ_NO_REQUANT, 2 * L3, 2 * L3_padded / M6_nb_l3,
                            M6_dModel_slice * L1 * L2);
                if (!last)
                    CFG_P3(kc + 1);
                else if (M6_p3_hidden)
                    cfg_drain(ptr_drain);
                else if (s + 1 < M6_nb_d)
                    CFG_GEMM1(0);
                FINISH();
            }
            if (M6_p3_hidden) {
                // Drain the stale beats so the next GEMM (here or in a later program) starts clean.
                launch_simd();
                if (s + 1 < M6_nb_d) CFG_GEMM1(0);
                FINISH_SIMD();
            } else {
                while (read_csr(STREAMER_BUSY_CSR));
            }
            asm volatile("fence" ::: "memory");
        }
        if (M6_p3_hidden) {
            // Behind partition 3: the next slice's first-tile inputs (dead since the last gemm2).
            if (snrt_is_dm_core() && s + 1 < M6_nb_d) {
                gather_in_tile(ptr_in, s + 1, lt0);
                gather_tw1(ptr_tw1, lt0);
                gather_tw2(ptr_tw2, lt0);
                snrt_dma_wait_all();
            }
        } else {
            // Compact layout: the psum overlays in/tw, so scatter and gather serially.
            snrt_cluster_hw_barrier();
            if (snrt_is_dm_core()) {
                snrt_dma_start_2d(ptr_output_l3 + s * M6_out_block_slice, ptr_P3_out, M6_out_block_slice,
                                  /*dst_stride=*/M6_out_block_full, /*src_stride=*/M6_out_block_slice,
                                  /*repeat=*/M6_out_nblk);
                snrt_dma_wait_all();
                if (s + 1 < M6_nb_d) {
                    gather_in_tile(ptr_in, s + 1, lt0);
                    gather_tw1(ptr_tw1, lt0);
                    gather_tw2(ptr_tw2, lt0);
                    snrt_dma_wait_all();
                }
            }
        }
        snrt_cluster_hw_barrier();
    }
    if (snrt_is_dm_core() && M6_p3_hidden) {
        snrt_dma_start_2d(ptr_output_l3 + (M6_nb_d - 1) * M6_out_block_slice, ptr_P3_out, M6_out_block_slice,
                          /*dst_stride=*/M6_out_block_full, /*src_stride=*/M6_out_block_slice,
                          /*repeat=*/M6_out_nblk);
        snrt_dma_wait_all();
    }
    snrt_cluster_hw_barrier();
#undef R13_DIM
#undef CFG_GEMM
#undef CFG_GEMM1
#undef CFG_P3
#undef FINISH
#undef FINISH_SIMD

    if (snrt_global_core_idx() == 0) {
        uint32_t end_cycles = snrt_mcycle();
        printf("[%d cc] Simbacore elapsed time: %u cycles\n", end_cycles, simbacore_cycles);
        printf("[%d cc] Snitch elapsed time: %u cycles\n", end_cycles, end_cycles - start_cycles);

        err += check_result_sample(ptr_output_l3, M6_partition3_expected, M6_test_samples_expected, nb_test_samples,
                                   "partition3_out (L3)");
        printf("Test FFT 3-way tiled (outer dModel-tile): (%d x %d), L1=%d L2=%d L3=%d, nb_d=%d nb_l3=%d\n", seqLen,
               dModel, L1, L2, L3, M6_nb_d, M6_nb_l3);
        printf("%s: %u/%d errors.\n", err ? "FAIL" : "PASS", err, nb_test_samples);
    }
    snrt_cluster_hw_barrier();
    return err;
}

int main() { return test(); }
