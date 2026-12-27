// SPDX-License-Identifier: GPL-3.0-or-later
// See crossed.cpp for the trainer. The fast path never depends
// on a data-dependent sparsity assumption.
#pragma once
#include <algorithm>
#include <cstdint>

namespace crossed {
// One accumulator per colour. Same embedding viewed from each army's home
// rank, files unchanged. Never mix the colours until the leaf is evaluated.
constexpr int H = 128, Width = 2*H;
struct State {
    int16_t army[2][Width];
};
struct Context {
    int turn, king[2];             // absolute a1=0 squares
    int phase, queens, clock;      // (n-1)/4, min(2, queens), min(99, clock)
};
struct Model {
    int8_t piece[6*64][Width];
    int8_t king[2][64][Width];     // friendly and opposing offsets
    int8_t head[8][3][2][4][H];   // selected by piece and queen counts
    int32_t bias[8][100][2];
    float scale[8][3][2];

    // type = 0..5. For a promotion subtract the pawn and add the new type.
    // The generator can provide the removed/added squares directly.
    template<int Sign>
    void change(State& s, int side, int type, int square) const {
        auto& row = piece[type*64+(square^(side*56))];
        for (int j = 0; j < Width; ++j) s.army[side][j] += Sign*row[j];
    }

    struct Output { float a, d; };  // WDL = softmax(a,d,-a)
    using Activations = int16_t[2][Width];
    Output forward(const State& state, Context c, Activations& x) const {
        for (int p = 0; p < 2; ++p) {
            int side = c.turn^p, flip = side*56;
            auto& own = king[0][c.king[side]^flip];
            auto& other = king[1][c.king[1-side]^flip];
            for (int j = 0; j < Width; ++j) {
                int16_t raw = state.army[side][j]+own[j]+other[j];
                x[p][j] = std::clamp<int16_t>(raw,0,127);
            }
        }
        // Per latent dimension, retain all four entries of a 2x2 outer
        // product. The diagonal is formation, the off-diagonal is opposition.
        int16_t products[4][H];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < H; ++j) products[i][j] = x[i/2][j]*x[i%2][j+H];

        float out[2];
        for (int k = 0; k < 2; ++k) {
            auto& w = head[c.phase][c.queens][k];
            // 512 * 127^2 * 128 < 2^30. Convert the bias before addition.
            int32_t sum = 0;
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < H; ++j) sum += products[i][j]*w[i][j];
            out[k] = (float(sum)+float(bias[c.phase][c.clock][k]))*scale[c.phase][c.queens][k];
        }
        return {out[0],out[1]};
    }
    Output eval(const State& state, Context c) const {
        Activations x;
        return forward(state,c,x);
    }
};
static_assert(sizeof(State) == 1024);
static_assert(sizeof(Model) == 162240);
}  // namespace crossed
