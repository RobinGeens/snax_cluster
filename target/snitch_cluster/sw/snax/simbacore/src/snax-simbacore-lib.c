// Copyright 2025 KU Leuven.
// Not released under license. All rights reserved.
//
// Author: Robin Geens <robin.geens@kuleuven.be>

#include "snax-simbacore-lib.h"
#include <stdint.h>
#include "streamer_csr_addr_map.h"

// Start the Streamer, including the two delayed Streamers (R10 and R11).
void start_simbacore_and_streamers(bool R10_en, uint32_t R10_start_cnt, bool R11_en, uint32_t R11_start_cnt) {
    _set_streamer_start();
    _set_simbacore_start();  // SimbaCore must start before the delayed streamers can start

    if (R10_en) {
        while (read_csr(R10_DELAY_GAUGE) < R10_start_cnt);
        write_csr(DELAYED_START_READER_10, 1);
#ifdef VERBOSE
        printf("[%d cc] Streamer R10 can start\r\n", snrt_mcycle());
#endif
    }

    if (R11_en) {
        while (read_csr(R11_DELAY_GAUGE) < R11_start_cnt);
        write_csr(DELAYED_START_READER_11, 1);
#ifdef VERBOSE
        printf("[%d cc] Streamer R11 can start\r\n", snrt_mcycle());
#endif
    }
}

// Stall until Streamer and GEMM accelerator finish
void wait_simbacore_and_streamer() {
#ifdef VERBOSE
    printf("[%d cc] Waiting for SimbaCore to finish...\r\n", snrt_mcycle());
#endif
    write_csr(STREAMER_START_CSR, 0);
    write_csr(SIMBACORE_START, 0);
    write_csr(DELAYED_START_READER_10, 0);
    write_csr(DELAYED_START_READER_11, 0);
    while (read_csr(SIMBACORE_BUSY));  // 1185 = 0x4a1
#ifdef VERBOSE
    printf("[%d cc] SimbaCore has finished. Waiting for Streamers...\r\n", snrt_mcycle());
#endif
    while (read_csr(STREAMER_BUSY_CSR));  // 1177 = 0x499
#ifdef VERBOSE
    printf("[%d cc] Streamers and SimbaCore have finished\r\n", snrt_mcycle());
#endif
}

// Read performance counter of the Streamer, a read-only CSR
uint32_t read_streamer_perf_counter() {
    uint32_t perf_counter = read_csr(STREAMER_PERFORMANCE_COUNTER_CSR);
    return perf_counter;
}

// Read performance counter of GEMM, a read-only CSR
uint32_t read_simbacore_perf_counter() {
    uint32_t perf_counter = read_csr(SIMBACORE_PERFORMANCE_COUNTER);
    return perf_counter;
}

#if __has_include("occamy_base_addr.h")
#include "occamy_base_addr.h"
#endif

void simba_dma_fill_zero(void* dst, uint32_t len) {
#ifdef WIDE_ZERO_MEM_BASE_ADDR
    uint64_t dst_wide = (uint64_t)(uintptr_t)dst + ((uint64_t)snrt_cluster_base_addrh() << 32);
    snrt_dma_start_1d_wideptr(dst_wide, WIDE_ZERO_MEM_BASE_ADDR, len);
#else
    // There is no zero memory in the standalone cluster, this window just reads zeros from the TB memory
    snrt_dma_start_1d(dst, (void*)snrt_zero_memory_ptr(), len);
#endif
}

static const int32_t TOLERANCE = 1;

static inline bool values_match_u8_lsb(uint8_t output_value, uint8_t golden_value) {
    if ((output_value == 0 && golden_value == 128) ||  // +0 == -0
        (output_value == 128 && golden_value == 0))
        return true;

    int16_t diff = (int16_t)output_value - (int16_t)golden_value;
    return (diff >= -TOLERANCE) && (diff <= TOLERANCE);
}

static inline bool values_match_u16_lsb(uint16_t output_value, uint16_t golden_value) {
    if ((output_value == 0 && golden_value == 0x8000u) ||  // +0 == -0
        (output_value == 0x8000u && golden_value == 0))
        return true;

    int32_t diff = (int32_t)output_value - (int32_t)golden_value;
    return (diff >= -TOLERANCE) && (diff <= TOLERANCE);
}

// Check result, word-by-word. data_length in bytes
uint32_t check_result_all(uint8_t* output, uint8_t* output_golden, int32_t data_length) {
    uint32_t err         = 0;
    int32_t num_elements = data_length / sizeof(uint8_t);
    printf("Checking results: %d bytes (%d elements)\r\n", data_length, num_elements);

    for (int i = 0; i < num_elements; i++) {
        uint8_t output_value = output[i];
        uint8_t golden_value = output_golden[i];
        if (!values_match_u8_lsb(output_value, golden_value)) {
            err++;
            printf("FAIL out[%d] = %d,\tref = %d\r\n", i, output_value, golden_value);
        } else {
            printf("PASS out[%d] = %d,\tref = %d\r\n", i, output_value, golden_value);
        }
    }
    return err;
}

uint32_t check_result_all_u16(uint16_t* output, uint16_t* output_golden, int32_t data_length) {
    uint32_t err         = 0;
    int32_t num_elements = data_length / sizeof(uint16_t);
    printf("Checking results (u16): %d bytes (%d elements)\r\n", data_length, num_elements);

    for (int i = 0; i < num_elements; i++) {
        uint16_t output_value = output[i];
        uint16_t golden_value = output_golden[i];
        if (!values_match_u16_lsb(output_value, golden_value)) {
            err++;
            printf("FAIL out[%d] = %u,\tref = %u\r\n", i, output_value, golden_value);
        } else {
            printf("PASS out[%d] = %u,\tref = %u\r\n", i, output_value, golden_value);
        }
    }
    return err;
}

// Check some samples of ther result to speed up verification
uint32_t check_result_sample_verbose(uint8_t* output, uint8_t* output_golden, int32_t* sample_indices,
                                     int32_t test_sample_count, const char* tensor_name, bool verbose) {
    uint32_t err = 0;
    printf("Checking results: sampling %d elements\r\n", test_sample_count);

    for (int i = 0; i < test_sample_count; i++) {
        int sample_index     = sample_indices[i];
        uint8_t output_value = output[sample_index];
        uint8_t golden_value = output_golden[sample_index];
        if (values_match_u8_lsb(output_value, golden_value)) {
            if (verbose)
                printf("PASS %s[%d] = %d,\tref = %d\r\n", tensor_name, sample_index, output_value, golden_value);
        } else {
            err++;
            if (verbose)
                printf("FAIL %s[%d] = %d,\tref = %d\r\n", tensor_name, sample_index, output_value, golden_value);
        }
    }
    return err;
}

uint32_t check_result_sample(uint8_t* output, uint8_t* output_golden, int32_t* sample_indices,
                             int32_t test_sample_count, const char* tensor_name) {
    return check_result_sample_verbose(output, output_golden, sample_indices, test_sample_count, tensor_name, true);
}

// Check some samples interpreting the buffers as uint16_t elements
uint32_t check_result_sample_u16_verbose(uint16_t* output, uint16_t* output_golden, int32_t* sample_indices,
                                         int32_t test_sample_count, const char* tensor_name, bool verbose) {
    uint32_t err = 0;
    printf("Checking results (u16): sampling %d elements\r\n", test_sample_count);

    for (int i = 0; i < test_sample_count; i++) {
        int sample_index      = sample_indices[i];
        uint16_t output_value = output[sample_index];
        uint16_t golden_value = output_golden[sample_index];
        if (!values_match_u16_lsb(output_value, golden_value)) {
            err++;
            if (verbose)
                printf("FAIL %s[%d] = %u,\tref = %u\r\n", tensor_name, sample_index, output_value, golden_value);
        } else {
            if (verbose)
                printf("PASS %s[%d] = %u,\tref = %u\r\n", tensor_name, sample_index, output_value, golden_value);
        }
    }
    return err;
}

uint32_t check_result_sample_u16(uint16_t* output, uint16_t* output_golden, int32_t* sample_indices,
                                 int32_t test_sample_count, const char* tensor_name) {
    return check_result_sample_u16_verbose(output, output_golden, sample_indices, test_sample_count, tensor_name, true);
}

uint32_t check_result_sample_swz(const uint8_t* output, const uint8_t* output_golden, const int32_t* sample_indices,
                                 const int32_t* sample_indices_swz, int32_t test_sample_count,
                                 const char* tensor_name) {
    uint32_t err = 0;
    printf("Checking results: sampling %d elements\r\n", test_sample_count);
    for (int i = 0; i < test_sample_count; i++) {
        uint8_t output_value = output[sample_indices_swz[i]];
        uint8_t golden_value = output_golden[sample_indices[i]];
        if (!values_match_u8_lsb(output_value, golden_value)) {
            err++;
            printf("FAIL %s[%d] = %d,\tref = %d\r\n", tensor_name, sample_indices[i], output_value, golden_value);
        }
    }
    return err;
}

// Initialize cycle counter (call once at program start)
void init_cycle_counter(void) {
    // Reset and start the cycle counter
    snrt_reset_perf_counter(SNRT_PERF_CNT0);
    snrt_start_perf_counter(SNRT_PERF_CNT0, SNRT_PERF_CNT_CYCLES, 0);
}
