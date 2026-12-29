// Copyright 2026 KU Leuven. memsim — RV32IMA(+FP-as-int) functional interpreter.
#pragma once
#include "hart.hpp"
#include "machine.hpp"

// State of the xDMA instruction sequence of one hart.
struct DmaStage {
    uint64_t src = 0, dst = 0;
    uint32_t dst_stride = 0, src_stride = 0, repeat = 1;
};

// Execute one instruction of hart `h`.
Step interp_step(Machine& m, Hart& h, DmaStage& dma);
