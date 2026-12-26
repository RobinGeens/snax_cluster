// Copyright 2025 KU Leuven.
// Not released under license. All rights reserved.
//
// Author: Robin Geens <robin.geens@kuleuven.be>
//
// EinFFT MLP with the four matmuls of a branch in one bank-conflict-free IS_OSGEMM launch.
// See docs/dataflow/06_einfft_mlp.md and docs/dataflow/20_double_gemm_conflict_free.md.

#include "data.h"
#include "snax-simbacore-lib.h"

#define _ALIGN64(p) ((uint8_t*)(((uintptr_t)(p) + 63u) & ~(uintptr_t)63u))

#define SB 128u  // skip-128 block: low 128 B of every 256 B = banks 0-15, high 128 B = banks 16-31
// Physical footprint of a logical buffer of `len` bytes in the skip-128 layout (len % 128 == 0).
#define SKIP_BYTES(len) (2u * (uint32_t)(len))

#define NB_BRANCHES M3_nBranches
#define NB_ITERS (nb_chunks * 2 * NB_BRANCHES)  // chunks x 2 layers x nBranches, layer-major
#define NB_STAGES 3

// Physical footprint of the weights of one matmul (M3_w_block B pieces on 256 B centres).
#define W_BYTES ((2u * SB / M3_w_block) * M3_length_w_branch)
// Allocate a [2] ping-pong pair of contiguous buffers off the running pointer `s`.
#define ALLOC_C2(arr, len)            \
    do {                              \
        arr[0] = s;                   \
        s      = _ALIGN64(s + (len)); \
        arr[1] = s;                   \
        s      = _ALIGN64(s + (len)); \
    } while (0)

// DMA a contiguous L3 buffer into a skip-128 TCDM buffer (each 128 B block on a 256 B centre).
static inline void dma_scatter_128(void* dst_skip, const void* src_contig, uint32_t len) {
    snrt_dma_start_2d(dst_skip, src_contig, SB, 2 * SB, SB, len / SB);
}
static inline void dma_scatter_w(void* dst_skip, const void* src_contig) {
    snrt_dma_start_2d(dst_skip, src_contig, M3_w_block, 2 * SB, M3_w_block, M3_length_w_branch / M3_w_block);
}

// Streamer programs latch at START and are written while the previous launch runs;
// the SimbaCore mode/shape CSRs are read live, so they are written right before START.

// SimbaCore starts first: it must hold the new mode before the readers deliver their first beat.
// Combined OS+IS GEMM launch (R11 is a delayed streamer and needs its own start pulse).
static inline void gemm_start(void) {
    _set_simbacore_start();
    _set_streamer_start();
    write_csr(DELAYED_START_READER_11, 1);
    write_csr(STREAMER_START_CSR, 0);
    write_csr(SIMBACORE_START, 0);
    write_csr(DELAYED_START_READER_11, 0);
}

static inline void simd_pulse(void) {
    _set_simbacore_start();
    _set_streamer_start();
    write_csr(STREAMER_START_CSR, 0);
    write_csr(SIMBACORE_START, 0);
}

static inline void wait_busy(void) {
    while (read_csr(SIMBACORE_BUSY));
    while (read_csr(STREAMER_BUSY_CSR));
}

int main(void) {
    int err = 0;

    static uint8_t* l3_out_re[2] = {NULL, NULL};
    static uint8_t* l3_out_im[2] = {NULL, NULL};
    if (snrt_global_core_idx() == 0) {
        (void)snrt_l3alloc(16 * 1024);
        l3_out_re[0] = (uint8_t*)snrt_l3alloc(M3_length_output_1_real);
        l3_out_im[0] = (uint8_t*)snrt_l3alloc(M3_length_output_1_imag);
        l3_out_re[1] = (uint8_t*)snrt_l3alloc(M3_length_output_2_real);
        l3_out_im[1] = (uint8_t*)snrt_l3alloc(M3_length_output_2_imag);
    }
    snrt_cluster_hw_barrier();

    // Per-iteration L3 sources/sinks, indexed [layer]. The DM core offsets each by branch.
    uint8_t* x_re_l3[2]    = {M3_x_real, M3_x_2_real};
    uint8_t* x_im_l3[2]    = {M3_x_imag, M3_x_2_imag};
    uint8_t* x_re_cv_l3[2] = {M3_x_real_conv, M3_x_2_real_conv};
    uint8_t* x_im_cv_l3[2] = {M3_x_imag_conv, M3_x_2_imag_conv};
    uint8_t* w_re_l3[2]    = {M3_weight_1_real, M3_weight_2_real};
    uint8_t* w_im_l3[2]    = {M3_weight_1_imag, M3_weight_2_imag};
    uint8_t* w_re_is_l3[2] = {M3_weight_1_real_is, M3_weight_2_real_is};
    uint8_t* w_im_is_l3[2] = {M3_weight_1_imag_is, M3_weight_2_imag_is};
    uint16_t* b_re_l3[2]   = {M3_bias_1_real_mini, M3_bias_2_real_mini};
    uint16_t* b_im_l3[2]   = {M3_bias_1_imag_full, M3_bias_2_imag_full};

    // Two overlapped skip heaps (OS half in banks 0-15, IS half in banks 16-31) and a contiguous SIMD region.
    // The streamers walk [x_re | x_im], [W_re | W_im] and [rr | ii] (OS) and [x_re_cv | x_im_cv],
    // [W_im_is | W_re_is] (IS) as one buffer each, so the pairs are adjacent.
    uint32_t os_base = ((uint32_t)snrt_l1_next() + 255u) & ~255u;
    uint8_t* p       = (uint8_t*)os_base;
    uint8_t *ptr_x[2], *ptr_w[2];
    for (int k = 0; k < 2; k++) {
        ptr_x[k] = p;
        p += 2 * SKIP_BYTES(M3_length_x_branch);
        ptr_w[k] = p;
        p = (uint8_t*)(((uint32_t)p + 2 * W_BYTES + 255u) & ~255u);
    }
    uint8_t* ptr_rr = p;
    uint8_t* ptr_ii = p + SKIP_BYTES(M3_length_d);
    p += 2 * SKIP_BYTES(M3_length_d);
    uint32_t os_end = (uint32_t)p;

    p = (uint8_t*)(os_base + SB);
    uint8_t *ptr_x_cv[2], *ptr_w_is[2], *ptr_P[2];
    for (int k = 0; k < 2; k++) {
        ptr_x_cv[k] = p;
        p += 2 * SKIP_BYTES(M3_length_x_branch);
        ptr_w_is[k] = p;
        p = (uint8_t*)((((uint32_t)p + 2 * W_BYTES + 127u) & ~255u) + SB);
        ptr_P[k] = p;
        p += SKIP_BYTES(M3_length_cd);
    }
    uint32_t is_end = (uint32_t)p;

    uint8_t* s           = _ALIGN64((uint8_t*)(os_end > is_end ? os_end : is_end));
    uint16_t* ptr_bf16_a = (uint16_t*)s;
    s                    = _ALIGN64(s + M3_length_bf16);
    uint16_t* ptr_b_re[2];
    ALLOC_C2(ptr_b_re, M3_length_bias_mini_branch);
    uint8_t* ptr_out_re[2];
    ALLOC_C2(ptr_out_re, M3_length_out_branch);
    uint8_t* ptr_out_im[2];
    ALLOC_C2(ptr_out_im, M3_length_out_branch);

    uint32_t simbacore_cycles = 0, start_cycles = 0;

    // GEMM program for buffer `buf`: OS [rr | ii] = [x_re @ W_re | x_im @ W_im],
    // IS P = b_im + [x_re | x_im] @ [W_im ; W_re].
#define CFG_GEMM(buf)                                                                                    \
    do {                                                                                                 \
        set_streamer_csr((uint32_t)ptr_x[buf], M3_R0_ss, M3_R0_tb, M3_R0_ts, M3_R0_en,            /* R0 */  \
                         (uint32_t)ptr_w[buf], M3_R1_ss, M3_R1_tb, M3_R1_ts, M3_R1_en,            /* R1 */  \
                         0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,              /* R2..R5 */ \
                         0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,              /* R6..R9 */ \
                         0, 0, 0, 0, 0,                                                           /* R10 */ \
                         (uint32_t)ptr_x_cv[buf], M3_R11_ss, M3_R11_tb, M3_R11_ts, M3_R11_en,     /* R11 */ \
                         (uint32_t)ptr_w_is[buf], M3_R12_ss, M3_R12_tb, M3_R12_ts, M3_R12_en,     /* R12 */ \
                         (uint32_t)ptr_P[buf], M3_R13_ss, M3_R13_tb, M3_R13_ts, M3_R13_en,        /* R13: psum-in */ \
                         (uint32_t)ptr_rr, M3_W0_ss, M3_W0_tb, M3_W0_ts, M3_W0_en,                /* W0 */ \
                         0, 0, 0, 0, 0, 0, 0, 0, 0, 0,                                            /* W1..W2 */ \
                         (uint32_t)ptr_P[buf], M3_W3_ss, M3_W3_tb, M3_W3_ts, M3_W3_en             /* W3: psum-out */ \
        );                                                                                               \
    } while (0)

    if (snrt_global_core_idx() == 0) {
        printf("\nStarting program: einfft-double-conflictfree (L=%u, dModel=%u, dPerB=%u, nBranches=%u)\n\n", seqLen,
               dModel, M3_dPerB, M3_nBranches);
        printf("Expected L1 TCDM usage: %u B (%u KiB)\n", (uint32_t)L1_TCDM_PEAK_BYTES,
               (uint32_t)(L1_TCDM_PEAK_BYTES / 1024));
        init_cycle_counter();
        start_cycles = snrt_mcycle();
        // OS K = IS N = dPerB, OS N = IS K = 2 * dPerB. The SIMD passes only read D_MODEL as n_acc.
        set_simbacore_csr(M3_IS_OSGEMM_NO_REQUANT, seqLen, M3_dPerB, 2 * M3_dPerB, 1, M3_dPerB);
        CFG_GEMM(0);
    }

    // Software-pipelined: iteration i in [0, NB_ITERS + NB_STAGES - 1).
    //   transfer_in  iteration i    (DM core)   -> buf i%2
    //   compute      iteration i-1  (core 0)    -> buf (i-1)%2
    //   transfer_out iteration i-2  (DM core)   -> buf (i-2)%2
    for (uint32_t i = 0; i < NB_ITERS + NB_STAGES - 1; i++) {
        // ---- Stage 1: DMA inputs for iteration i (skip-128 scatter) + seed psum P ----
        if (i < NB_ITERS && snrt_is_dm_core()) {
            int buf = i % 2, layer = (i / NB_BRANCHES) % 2, b = i % NB_BRANCHES;
            uint32_t xo = b * M3_length_x_branch, wo = b * M3_length_w_branch;
            dma_scatter_128(ptr_x[buf], x_re_l3[layer] + xo, M3_length_x_branch);
            dma_scatter_128(ptr_x[buf] + SKIP_BYTES(M3_length_x_branch), x_im_l3[layer] + xo, M3_length_x_branch);
            dma_scatter_128(ptr_x_cv[buf], x_re_cv_l3[layer] + xo, M3_length_x_branch);
            dma_scatter_128(ptr_x_cv[buf] + SKIP_BYTES(M3_length_x_branch), x_im_cv_l3[layer] + xo, M3_length_x_branch);
            dma_scatter_w(ptr_w[buf], w_re_l3[layer] + wo);
            dma_scatter_w(ptr_w[buf] + W_BYTES, w_im_l3[layer] + wo);
            dma_scatter_w(ptr_w_is[buf], w_im_is_l3[layer] + wo);
            dma_scatter_w(ptr_w_is[buf] + W_BYTES, w_re_is_l3[layer] + wo);
            // Real bias stays contiguous (read by the single-array SIMD fuse).
            snrt_dma_start_1d((uint8_t*)ptr_b_re[buf], (uint8_t*)(b_re_l3[layer]) + b * M3_length_bias_mini_branch,
                              M3_length_bias_mini_branch);
            // Seed psum P = b_im; the IS core accumulates ri + ir on top.
            dma_scatter_128(ptr_P[buf], (uint8_t*)(b_im_l3[layer]) + b * M3_length_bias_im_branch, M3_length_cd);
        }

        // ---- Stage 2: compute iteration i-1 (core 0) ----
        if (i >= 1 && i < NB_ITERS + 1 && snrt_global_core_idx() == 0) {
            int buf = (i - 1) % 2, layer = ((i - 1) / NB_BRANCHES) % 2;
            uint8_t* out_re         = ptr_out_re[buf];
            uint8_t* out_im         = ptr_out_im[buf];
            uint32_t add_bias_mode  = (layer == 0) ? M3_SIMD_ADD_BF16_RELU_REQUANT : M3_SIMD_ADD_BF16_REQUANT;
            uint32_t narrow_im_mode = (layer == 0) ? M3_SIMD_NOOP_BF16_REQUANT_RELU : M24_SIMD_NOOP_BF16_REQUANT;

            write_csr(MODE, M3_IS_OSGEMM_NO_REQUANT);
            gemm_start();
            // ============ REAL fuse (2 launches): out_re = ReLU?(widen(fp8(rr - ii)) + b_re) ============
            // pass1': FP8 SUB + requant: rr - ii -> bf16_a (rr/ii live skip-128 in the OS half).
            set_simd_streamer_csr((uint32_t)ptr_rr, M3_R7_widen_ss, M3_R7_widen_tb, M3_R7_widen_ts,
                                  (uint32_t)ptr_ii, M3_R13_fp8_skip_ss, M3_R13_fp8_skip_tb, M3_R13_fp8_skip_ts,
                                  (uint32_t)ptr_bf16_a, M3_W3_widen_ss, M3_W3_widen_tb, M3_W3_widen_ts);
            wait_busy();
            simbacore_cycles += read_simbacore_perf_counter();

            write_csr(MODE, M3_SIMD_SUB_FP8_REQUANT);
            simd_pulse();
            // pass2': BF16 ADD bias + requant (+ ReLU in layer 1) -> out_re (FP8)
            set_simd_streamer_csr((uint32_t)ptr_bf16_a, M3_R7_bf16_ss, M3_R7_bf16_tb, M3_R7_bf16_ts,
                                  (uint32_t)ptr_b_re[buf], M3_R13_bias_ss, M3_R13_bias_tb, M3_R13_bias_ts,
                                  (uint32_t)out_re, M3_W3_fp8_ss, M3_W3_fp8_tb, M3_W3_fp8_ts);
            wait_busy();
            simbacore_cycles += read_simbacore_perf_counter();

            write_csr(MODE, add_bias_mode);
            simd_pulse();
            // ============ IMAG fuse: out_im = ReLU?(P) narrowed to FP8 ============
            // The add (ri+ir) and bias were folded into the IS-core psum P, so only the
            // ReLU + BF16->FP8 narrow remains. P lives skip-128 in the IS half (R7_bf16_skip);
            // out_im is contiguous.
            set_simd_streamer_no_b((uint32_t)ptr_P[buf], M3_R7_bf16_skip_ss, M3_R7_bf16_skip_tb, M3_R7_bf16_skip_ts,
                                   (uint32_t)out_im, M3_W3_fp8_ss, M3_W3_fp8_tb, M3_W3_fp8_ts);
            wait_busy();
            simbacore_cycles += read_simbacore_perf_counter();

            write_csr(MODE, narrow_im_mode);
            simd_pulse();
            if (i < NB_ITERS) CFG_GEMM(i % 2);  // next branch's GEMM program
            wait_busy();
            simbacore_cycles += read_simbacore_perf_counter();
        }

        // ---- Stage 3: spill iteration i-2 outputs to L3 (contiguous) ----
        if (i >= NB_STAGES - 1 && snrt_is_dm_core()) {
            uint32_t it = i - (NB_STAGES - 1);
            int buf = it % 2, layer = (it / NB_BRANCHES) % 2, b = it % NB_BRANCHES;
            snrt_dma_start_1d(l3_out_re[layer] + b * M3_length_out_branch, ptr_out_re[buf], M3_length_out_branch);
            snrt_dma_start_1d(l3_out_im[layer] + b * M3_length_out_branch, ptr_out_im[buf], M3_length_out_branch);
        }

        if (snrt_is_dm_core()) snrt_dma_wait_all();
        snrt_cluster_hw_barrier();
    }

    // --- Verification ---
    if (snrt_global_core_idx() == 0) {
        uint32_t end_cycles = snrt_mcycle();
        printf("[%u cc] Simbacore elapsed time: %u cycles\n", end_cycles, simbacore_cycles);
        printf("[%u cc] Snitch elapsed time: %u cycles\n", end_cycles, end_cycles - start_cycles);

        err += check_result_sample(l3_out_re[0], M3_output_1_real, M3_test_samples_output_1_real, nb_test_samples,
                                   "l1_real");
        err += check_result_sample(l3_out_im[0], M3_output_1_imag, M3_test_samples_output_1_imag, nb_test_samples,
                                   "l1_imag");
        err += check_result_sample(l3_out_re[1], M3_output_2_real, M3_test_samples_output_2_real, nb_test_samples,
                                   "l2_real");
        err += check_result_sample(l3_out_im[1], M3_output_2_imag, M3_test_samples_output_2_imag, nb_test_samples,
                                   "l2_imag");
        printf("%s: %u/%d errors.\n", err ? "FAIL" : "PASS", err, 4 * nb_test_samples);
    }

    snrt_cluster_hw_barrier();
    return err;
}
