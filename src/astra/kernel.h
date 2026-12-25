// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "folded.h"
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace astra63 {
// groups: also what our army's products and theirs give to a, then to d.
// Clip and reduce one block at a time, keeping temporary products in registers.
inline crossed::Model::Output project(const crossed::PieceCore& net,const crossed::SmallState& s,
                                     crossed::PieceContext c,float* groups=nullptr) {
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
    __m256i sum[2][2]{};
    for (int j=0;j<n;j+=16) {
        auto a0=clip(u,a,j),b0=clip(v,b,j),a1=clip(u,a,j+n),b1=clip(v,b,j+n);
        auto add=[&](int p,__m256i x,__m256i y) {
            auto prod=_mm256_mullo_epi16(x,y);
            for (int k:{0,1})
                sum[k][p/2]=_mm256_add_epi32(sum[k][p/2],_mm256_madd_epi16(prod,bytes(net.head[k][p]+j)));
        };
        add(0,a0,a1); add(1,a0,b1); add(2,b0,a1); add(3,b0,b1);
    }
    float out[2];
    for (int k:{0,1}) {
        auto t=_mm256_hadd_epi32(sum[k][0],sum[k][1]);
        t=_mm256_hadd_epi32(t,t);
        auto r=_mm_add_epi32(_mm256_castsi256_si128(t),_mm256_extracti128_si256(t,1));
        int part[2]={_mm_cvtsi128_si32(r),_mm_extract_epi32(r,1)},total=part[0]+part[1];
        if (groups) for (int g:{0,1}) groups[2*k+g]=float(part[g])*net.scale[k];
        for (int p:{0,1})
            total+=127*std::min<int>(127,s.material[u^p])*net.material[k][p];
        out[k]=(float(total)+float(net.bias[c.row()][c.clock][k]))*net.scale[k];
    }
    return {out[0],out[1]};
#else
    if (groups) {
        int16_t x[2][2*crossed::N];
        for (int p:{0,1}) for (int j=0;j<2*crossed::N;++j)
            x[p][j]=int16_t(std::clamp(s.army[c.turn^p][j]+net.opponent[c.king[c.turn^p^1]^(56*(c.turn^p))][j],0,127));
        for (int k:{0,1}) for (int g:{0,1}) {
            int total=0;
            for (int q:{0,1}) for (int j=0;j<crossed::N;++j) total+=x[g][j]*x[q][j+crossed::N]*net.head[k][2*g+q][j];
            groups[2*k+g]=float(total)*net.scale[k];
        }
    }
    return net.eval(s,c);
#endif
}
} // namespace astra63
