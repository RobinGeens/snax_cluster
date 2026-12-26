// Copyright 2025 KU Leuven.
// Not released under license. All rights reserved.
//
// Author: Robin Geens <robin.geens@kuleuven.be>

#include <stdbool.h>

#include "snrt.h"
#include "stdint.h"
#include "streamer_csr_addr_map.h"

#pragma once

// #define VERBOSE

// SimbaCore CSR
#define SIMBACORE_CSR_ADDR_BASE (STREAMER_PERFORMANCE_COUNTER_CSR + 1)
#define MODE (SIMBACORE_CSR_ADDR_BASE + 0)
#define SEQ_LEN (SIMBACORE_CSR_ADDR_BASE + 1)
#define D_MODEL (SIMBACORE_CSR_ADDR_BASE + 2)
#define DT_RANK (SIMBACORE_CSR_ADDR_BASE + 3)
#define D_INNER (SIMBACORE_CSR_ADDR_BASE + 4)
#define D_FINAL (SIMBACORE_CSR_ADDR_BASE + 5)
#define SIMBACORE_START (SIMBACORE_CSR_ADDR_BASE + 6)

// SimbaCore read-only CSR
#define SIMBACORE_BUSY (SIMBACORE_CSR_ADDR_BASE + 7)
#define SIMBACORE_PERFORMANCE_COUNTER (SIMBACORE_CSR_ADDR_BASE + 8)
#define R10_DELAY_GAUGE (SIMBACORE_CSR_ADDR_BASE + 9)   // Number of tiles that have been streamed out of osCore
#define R11_DELAY_GAUGE (SIMBACORE_CSR_ADDR_BASE + 10)  // Number of elements that have been streamed out of SUC
#define ISCORE_TILE_CNT (SIMBACORE_CSR_ADDR_BASE + 11)  // Number of tiles that have been streamed out of isCore






// Only stets the mode: rest is not used for SIMD
static inline void set_simbacore_simd_mode(uint32_t mode) { write_csr(MODE, mode); }
static inline void set_simbacore_simd_n_acc(uint32_t n_acc) { write_csr(D_MODEL, n_acc); }


#include "snax-simbacore-csr.h"

// Set CSR to start SimbaCore
static inline void _set_simbacore_start() { write_csr(SIMBACORE_START, 1); }

// Aligned so the SimbaCore START that follows sits in the same fetch line (docs/dataflow/08, START pair).
static inline void _set_streamer_start() {
    asm volatile(".balign 8\n csrwi " CSR_STR(STREAMER_START_CSR) ", 1");
}
void start_simbacore_and_streamers(bool R10_en, uint32_t R10_start_cnt, bool R11_en, uint32_t R11_start_cnt);

// Poll until Streamer and SimbaCore accelerator finish
void wait_simbacore_and_streamer();

// Read performance counter of the Streamer, a read-only CSR
uint32_t read_streamer_perf_counter();

// Read performance counter of GEMM, a read-only CSR
uint32_t read_simbacore_perf_counter();

// Zero a TCDM buffer via the DMA
void simba_dma_fill_zero(void* dst, uint32_t len);

uint32_t check_result_all(uint8_t* output, uint8_t* output_golden, int32_t data_length);
uint32_t check_result_all_u16(uint16_t* output, uint16_t* output_golden, int32_t data_length);
uint32_t check_result_sample_verbose(uint8_t* output, uint8_t* output_golden, int32_t* sample_indices,
                                     int32_t test_sample_count, const char* tensor_name, bool verbose);
uint32_t check_result_sample_u16_verbose(uint16_t* output, uint16_t* output_golden, int32_t* sample_indices,
                                         int32_t test_sample_count, const char* tensor_name, bool verbose);
uint32_t check_result_sample(uint8_t* output, uint8_t* output_golden, int32_t* sample_indices,
                             int32_t test_sample_count, const char* tensor_name);
uint32_t check_result_sample_u16(uint16_t* output, uint16_t* output_golden, int32_t* sample_indices,
                                 int32_t test_sample_count, const char* tensor_name);
// For buffers living at AGU-swizzled addresses: golden read at the logical index,
// result at its swizzled twin (both arrays come from datagen).
uint32_t check_result_sample_swz(const uint8_t* output, const uint8_t* output_golden, const int32_t* sample_indices,
                                 const int32_t* sample_indices_swz, int32_t test_sample_count, const char* tensor_name);

// Initialize cycle counter (call once at program start)
void init_cycle_counter(void);
