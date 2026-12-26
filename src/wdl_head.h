// SPDX-License-Identifier: GPL-3.0-or-later
// Win/draw/loss outputs of Stockfish's network: for each layer stack two more outputs (win and loss against draw) on its
// last hidden layer, its own value and the 50-move count, fitted to Lc0's search values (tools/wdl_head_fit.cpp).
#ifndef WDL_HEAD_H_INCLUDED
#define WDL_HEAD_H_INCLUDED

#include <algorithm>
#include <cmath>

#include "nnue/network.h"
#if defined(USE_AVX2)
    #include <immintrin.h>
#endif

namespace Stockfish {

struct WdlHead {
    static constexpr int Last = Eval::NNUE::NetworkArchitecture::LastDimensions, Inputs = Last + 8;
    float weight[Eval::NNUE::RawLayerStacks][2][Inputs];

    // What stands beside the last layer: the value (1 = 600), with the 50-move count, the count, one.
    static void extra(float* x, Value v, int rule50) {
        const float a = float(v) / 600, r = float(std::min(rule50, 100)) / 100;
        x[0] = a, x[1] = a * r, x[2] = r, x[3] = 1, x[4] = std::tanh(a), x[5] = std::tanh(a / 4), x[6] = std::abs(a) * r, x[7] = std::tanh(std::abs(a));
    }
    void logits(const Eval::NNUE::Network::Last& last, Value v, int rule50, float (&z)[2]) const {
        float e[8];
        extra(e, v, rule50);
        for (int k : {0, 1})
        {
            const float* w = weight[last.stack][k];
            float        s = 0;
            for (int i = 0; i < 8; ++i)
                s += w[Last + i] * e[i];
#if defined(USE_AVX2)
            __m256 sum = _mm256_setzero_ps();
            for (int i = 0; i < Last; i += 8)
                sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_loadu_ps(w + i), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(last.x + i))))));
            alignas(32) float t[8];
            _mm256_store_ps(t, sum);
            for (float x : t)
                s += x;
#else
            for (int i = 0; i < Last; ++i)
                s += w[i] * last.x[i];
#endif
            z[k] = s;
        }
    }
};

}  // namespace Stockfish

#endif
