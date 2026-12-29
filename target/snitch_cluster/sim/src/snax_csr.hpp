// Copyright 2026 KU Leuven. memsim — SNAX streamer and SimbaCore CSR numbers.
// Copy of streamer_csr_addr_map.h and snax-simbacore-lib.h in target/snitch_cluster/sw/snax/simbacore/include,
// keep in sync. Derivation of the stalls: target/snitch_cluster/sim/docs/memsim.md.
#pragma once
#include <cstdint>

enum : uint32_t {
    // One block per port, R0..R13 then W0..W3: base_ptr_lo/hi, s_stride (two for R7 and W3), t_bound[4],
    // t_stride[4], addr_remap_index.
    SNAX_STREAMER_CFG_LO = 960,
    SNAX_STREAMER_CFG_HI = 1177,

    SNAX_DELAYED_START_R10 = 1178,
    SNAX_DELAYED_START_R11 = 1179,
    SNAX_STREAMER_START = 1180,
    SNAX_STREAMER_BUSY = 1181,   // RO
    SNAX_STREAMER_PERF = 1182,   // RO

    // SimbaCore
    SNAX_MODE = 1183,
    SNAX_SEQ_LEN = 1184,
    SNAX_D_MODEL = 1185,
    SNAX_DT_RANK = 1186,
    SNAX_D_INNER = 1187,
    SNAX_D_FINAL = 1188,
    SNAX_SIMBACORE_START = 1189,
    SNAX_SIMBACORE_BUSY = 1190,   // RO
    SNAX_SIMBACORE_PERF = 1191,   // RO
    SNAX_R10_GAUGE = 1192,        // RO, osCore output tiles
    SNAX_R11_GAUGE = 1193,        // RO, SUC output elements
    SNAX_ISCORE_TILE_CNT = 1194,  // RO, isCore output beats
};

// Cycles of a SNAX CSR write.
static constexpr unsigned SNAX_CSR_WRITE_COST = 1;

// Stalls of the instruction that uses the result of a load, a multiplication or a division.
static constexpr unsigned LOAD_USE_STALL = 3;
static constexpr unsigned MUL_STALL = 3;
static constexpr unsigned DIV_STALL = 32;
// Cycles from the last arrival at the hardware barrier to its release.
static constexpr unsigned HW_BARRIER_RELEASE_COST = 2;
