// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "folded.h"
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace astra63 {
// Clip and reduce one block at a time, keeping temporary products in registers.
inline crossed::Model::Output project(const crossed::PieceCore& net,const crossed::SmallState& s,
                                     crossed::PieceContext c) {
#if defined(__AVX2__)
    constexpr int n=crossed::N;
    static_assert(n%16==0 && n==112);
    auto bytes=[](const int8_t* src) {
        return _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
    };
    int u=c.turn, v=1-u;
    const auto& a=net.opponent[c.king[v]^(56*u)];
    const auto& b=net.opponent[c.king[u]^(56*v)];
    auto clip=[&](int side,const int8_t* row,int j) {
        auto vec=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s.army[side]+j));
        auto z=_mm256_add_epi16(vec,bytes(row+j));
        return _mm256_min_epi16(_mm256_set1_epi16(127),_mm256_max_epi16(z,_mm256_setzero_si256()));
    };
    __m256i sum[2]{};
    for (int j=0;j<n;j+=16) {
        auto a0=clip(u,a,j),b0=clip(v,b,j),a1=clip(u,a,j+n),b1=clip(v,b,j+n);
        auto add=[&](int p,__m256i x,__m256i y) {
            auto prod=_mm256_mullo_epi16(x,y);
            for (int k:{0,1})
                sum[k]=_mm256_add_epi32(sum[k],_mm256_madd_epi16(prod,bytes(net.head[k][p]+j)));
        };
        add(0,a0,a1); add(1,a0,b1); add(2,b0,a1); add(3,b0,b1);
    }
    float out[2];
    for (int k:{0,1}) {
        auto r=_mm_add_epi32(_mm256_castsi256_si128(sum[k]),_mm256_extracti128_si256(sum[k],1));
        r=_mm_add_epi32(r,_mm_srli_si128(r,8));
        r=_mm_add_epi32(r,_mm_srli_si128(r,4));
        int total=_mm_cvtsi128_si32(r);
        for (int p:{0,1})
            total+=127*std::min<int>(127,s.material[u^p])*net.material[k][p];
        out[k]=(float(total)+float(net.bias[c.row()][c.clock][k]))*net.scale[k];
    }
    return {out[0],out[1]};
#else
    return net.eval(s,c);
#endif
}
} // namespace astra63
