// Copyright 2026 KU Leuven. memsim — conversion of FP8_ALT (e5m2) and BF16 (e8m7) to FP32.
// Formats: chisel-ssm/chisel-float/src/main/scala/fp_unit/DataType.scala.
#pragma once
#include <cstdint>
#include <cstring>

inline float fp8_alt_to_f32(uint8_t b) {
    int sign = (b >> 7) & 1;
    int exp  = (b >> 2) & 0x1f;
    int mant = b & 0x3;
    float m, v;
    if (exp == 0) {                         // subnormal: mant/4 * 2^-14
        v = (mant / 4.0f) * 0.00006103515625f;
    } else if (exp == 0x1f) {               // inf / nan
        v = mant ? __builtin_nanf("") : __builtin_huge_valf();
    } else {                                // normal: (1 + mant/4) * 2^(exp-15)
        m = 1.0f + mant / 4.0f;
        int e = exp - 15;
        v = m * (e >= 0 ? (float)(1u << e) : 1.0f / (float)(1u << (-e)));
    }
    return sign ? -v : v;
}

// The upper 16 bits of an FP32.
inline float bf16_to_f32(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
