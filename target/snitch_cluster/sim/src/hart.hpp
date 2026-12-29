// Copyright 2026 KU Leuven. memsim — per-hart architectural state.
#pragma once
#include <cstdint>
#include <unordered_map>

// Core CSRs
enum : uint32_t {
    CSR_FFLAGS = 0x001, CSR_FRM = 0x002, CSR_FCSR = 0x003,
    CSR_MSTATUS = 0x300, CSR_MISA = 0x301, CSR_MIE = 0x304, CSR_MTVEC = 0x305,
    CSR_MSCRATCH = 0x340, CSR_MEPC = 0x341, CSR_MCAUSE = 0x342,
    CSR_MTVAL = 0x343, CSR_MIP = 0x344,
    CSR_MCYCLE = 0xB00, CSR_MINSTRET = 0xB02, CSR_MCYCLEH = 0xB80,
    CSR_CYCLE = 0xC00, CSR_TIME = 0xC01,
    CSR_CLUSTER_BASE_L = 0xBC1, CSR_CLUSTER_BASE_H = 0xBC2, CSR_CORE_INFO = 0xBC3,
    CSR_HW_BARRIER = 0x7C2,
    CSR_MHARTID = 0xF14,
};

enum class HartState { Run, AtBarrier, BlockedPoll, Halted, Parked };

struct Hart {
    int id = 0;             // 0 = compute, 1 = DM
    uint32_t x[32] = {0};
    uint64_t f[32] = {0};   // raw bits
    uint32_t pc = 0;
    uint64_t cycle = 0;     // simulated time of this hart
    HartState state = HartState::Run;
    std::unordered_map<uint32_t, uint32_t> csr;  // all other CSRs

    // Poll detection: backward jumps to the same loop without progress.
    uint32_t poll_spins = 0;
    uint32_t last_backjump_pc = 0xffffffff;

    // Scoreboard: destination of the load, MUL or DIV in flight (0 = none) and the cycle its result is ready.
    uint32_t pend_reg = 0;
    uint64_t pend_ready = 0;

    inline void set(uint32_t r, uint32_t v) { if (r) x[r] = v; }
    inline uint32_t get(uint32_t r) const { return x[r]; }
};

// Result of one interpreter step.
enum class Step {
    Normal,
    Barrier,     // csrr x0, 0x7C2
    Halt,        // exit through tohost
    Wfi,
    PollRead,    // read of model state in a wait loop
};
