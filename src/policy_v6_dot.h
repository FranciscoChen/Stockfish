// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstring>

#include "nnue/simd.h"

namespace Stockfish::Policy {

template<typename Vector>
inline Vector load_bytes(const void* address) {
    Vector value;
    std::memcpy(&value, address, sizeof(value));
    return value;
}

// V6 activations in this kernel are 0..127. Two signed byte products fit
// in i16 even for -128 weights, so NNUE's pairwise maddubs is exact.
// The embedded output rows follow a file header and can be unaligned.
template<int Width = 256>
inline int dot(const u8* hidden, const i8* row) {
    namespace simd = Eval::NNUE::SIMD;
#if defined(USE_AVX512)
    auto sum = _mm512_setzero_si512();
    for (int j = 0; j < Width; j += 64)
        simd::m512_add_dpbusd_epi32(sum, load_bytes<__m512i>(hidden + j),
                                    load_bytes<__m512i>(row + j));
    return simd::m512_hadd(sum, 0);
#elif defined(USE_AVX2)
    auto sum = _mm256_setzero_si256();
    for (int j = 0; j < Width; j += 32)
        simd::m256_add_dpbusd_epi32(sum, load_bytes<__m256i>(hidden + j),
                                    load_bytes<__m256i>(row + j));
    return simd::m256_hadd(sum, 0);
#elif defined(USE_SSSE3)
    auto sum = _mm_setzero_si128();
    for (int j = 0; j < Width; j += 16)
        simd::m128_add_dpbusd_epi32(sum, load_bytes<__m128i>(hidden + j),
                                    load_bytes<__m128i>(row + j));
    return simd::m128_hadd(sum, 0);
#elif USE_NEON >= 8 || defined(USE_NEON_DOTPROD)
    auto sum = vdupq_n_s32(0);
    for (int j = 0; j < Width; j += 16)
    {
        auto h = vreinterpretq_s8_u8(vld1q_u8(hidden + j));
        auto w = vld1q_s8(row + j);
    #if defined(USE_NEON_DOTPROD)
        simd::dotprod_m128_add_dpbusd_epi32(sum, h, w);
    #else
        simd::neon_m128_add_dpbusd_epi32(sum, h, w);
    #endif
    }
    return simd::neon_m128_hadd(sum, 0);
#else
    int sum = 0;
    for (int j = 0; j < Width; ++j)
        sum += hidden[j] * row[j];
    return sum;
#endif
}

}  // namespace Stockfish::Policy
