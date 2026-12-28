// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <type_traits>
#if defined(__AVX2__) && !defined(TRIAL_SCALAR)
#  include <immintrin.h>
#  define TRIAL_SIMD 1
#else
#  define TRIAL_SIMD 0
#endif

namespace trial {
using i8 = std::int8_t;
using u8 = std::uint8_t;
using i16 = std::int16_t;
using i32 = std::int32_t;
constexpr int Width = 32;
struct alignas(32) Row { i8 w[Width]; };
struct alignas(32) Signal { u8 x[Width]; };
struct alignas(32) Sum {
    i16 x[Width];
    void add(const Row& r) {
        for (int k=0;k<Width;++k) x[k]+=r.w[k];
    }
};

// Fixed random numbers so every array is exercised before fitting. No
// dependence on sparsity, on the host's random library, or on training data.
struct Seed {
    uint32_t s=63297;
    int operator()(int lo,int hi) {
        s^=s<<13; s^=s>>17; s^=s<<5;
        int n=lo+int(s%unsigned(hi-lo+1));
        return n ? n : 1;
    }
    template<class T> void fill(T& x,int lo,int hi) {
        if constexpr (std::is_integral_v<T>) x=T((*this)(lo,hi));
        else for (auto& i:x) fill(i,lo,hi);
    }
    template<int K> void rows(Row (&r)[K],int lo,int hi) {
        for(auto& a:r) fill(a.w,lo,hi);
    }
};

#if TRIAL_SIMD
inline __m256i read32(const void* p) {
    return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}
inline void write32(void* p,__m256i v) {
    _mm256_storeu_si256(static_cast<__m256i*>(p),v);
}
inline int reduce(__m256i x) {
    __m128i s=_mm_add_epi32(_mm256_castsi256_si128(x),_mm256_extracti128_si256(x,1));
    s=_mm_add_epi32(s,_mm_srli_si128(s,8));
    return _mm_cvtsi128_si32(_mm_add_epi32(s,_mm_srli_si128(s,4)));
}
#endif

// Four adjacent input coefficients for each output, interleaved by output.
// 2 * 127 * 128 fits signed 16 bits, including the negative extreme.
template<int K> struct alignas(32) Dense {
    static_assert(K%4==0);
    i8 weight[K/4][Width][4];
    i32 bias[Width];

    void init(Seed& rng) {
        rng.fill(weight,-10,10);
        rng.fill(bias,600,3500);
    }
    template<bool Square=false, int Shift=6>
    void forward(const u8* x, u8* y, const Sum* facts=nullptr) const {
#if TRIAL_SIMD
        __m256i s[4];
        for (int k=0;k<4;++k) {
            s[k]=read32(bias+8*k);
            if (facts) {
                const auto f=_mm_loadu_si128(reinterpret_cast<const __m128i*>(facts->x+8*k));
                s[k]=_mm256_add_epi32(s[k],_mm256_slli_epi32(_mm256_cvtepi16_epi32(f),Shift));
            }
        }
        const auto ones=_mm256_set1_epi16(1);
        for (int i=0;i<K/4;++i) {
            i32 four;
            std::memcpy(&four,x+4*i,4);
            auto v=_mm256_set1_epi32(four);
            for (int j=0;j<4;++j) {
                auto p=_mm256_maddubs_epi16(v,read32(weight[i]+8*j));
                s[j]=_mm256_add_epi32(s[j],_mm256_madd_epi16(p,ones));
            }
        }
        __m256i h[2];
        for(int i=0;i<2;++i) {
            auto a=_mm256_packs_epi32(_mm256_srai_epi32(s[i*2],Shift),_mm256_srai_epi32(s[i*2+1],Shift));
            a=_mm256_min_epi16(_mm256_max_epi16(a,_mm256_setzero_si256()),_mm256_set1_epi16(127));
            if constexpr (Square) a=_mm256_srli_epi16(_mm256_mullo_epi16(a,a),7);
            h[i]=_mm256_permute4x64_epi64(a,0xd8);
        }
        write32(y,_mm256_permute4x64_epi64(_mm256_packus_epi16(h[0],h[1]),0xd8));
#else
        for(int j=0;j<Width;++j) {
            int s=bias[j];
            for(int i=0;i<K;++i) s+=x[i]*weight[i/4][j][i%4];
            int a=std::clamp((s>>Shift)+(facts?facts->x[j]:0),0,127);
            y[j]=u8(Square?a*a/128:a);
        }
#endif
    }
};

template<int K> inline int dot(const u8* x,const i8* w) {
    static_assert(K%32==0);
#if TRIAL_SIMD
    auto a=_mm256_setzero_si256();
    for (int j=0;j<K;j+=32)
        a=_mm256_add_epi32(a,_mm256_madd_epi16(_mm256_maddubs_epi16(read32(x+j),read32(w+j)),
                                              _mm256_set1_epi16(1)));
    return reduce(a);
#else
    int a=0;
    for(int j=0;j<K;++j) a+=x[j]*w[j];
    return a;
#endif
}
} // namespace trial
