// SPDX-License-Identifier: GPL-3.0-or-later
// Exact inference export for the shared variant. No dependency on Stockfish.
#pragma once
#include "crossed.h"
#include <cstring>
#include <type_traits>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace crossed {
constexpr int Material = 16, N = H-Material;
constexpr int Cost[6] = {2,6,6,10,18,0};

struct SmallState {
    int16_t army[2][2*N], material[2];
};
// Count all occupied squares, including both kings. The two impossible
// counts consume no space. Only old model conversion needs the bucket map.
constexpr int PieceRows=31, Clocks=100;
struct PieceContext {
    int turn,king[2],pieces,clock;
    int row() const { return pieces-2; }
};
constexpr int legacyPhase(int row) { return (row+1)/4; }

template<int Rows> struct FoldedTable {
    static_assert(Rows==8 || Rows==PieceRows);
    char magic[8] = {'C','R','O','S','S','6','3',Rows==8?'a':'b'};
    int8_t piece[384][2*N], opponent[64][2*N], head[2][4][N];
    int16_t material[2][2];
    int32_t bias[Rows][Clocks][2];
    float scale[2];

    // Verify every assumption. A future model with independent heads,
    // unfrozen material channels or out-of-range sums needs the full kernel.
    bool convert(const Model& m) {
        for (int t = 0; t < 8; ++t)
            for (int q = 0; q < 3; ++q)
                if (std::memcmp(m.head[t][q],m.head[0][0],sizeof m.head[0][0]) ||
                    std::memcmp(m.scale[t][q],m.scale[0][0],sizeof scale)) return false;
        std::memcpy(scale,m.scale[0][0],sizeof scale);
        for (int r=0;r<Rows;++r)
            std::memcpy(bias[r],m.bias[Rows==8?r:legacyPhase(r)],sizeof bias[r]);
        for (int j = 0; j < Width; ++j) {
            int k = (j/H)*N+j%H-Material;
            for (int i = 0; i < 384; ++i) {
                int w = m.piece[i][j];
                if (j%H < Material) {
                    if (w != (j < H ? Cost[i/64] : 0)) return false;
                } else {
                    if (i/64 == 5) w += m.king[0][i%64][j];
                    if (w < -128 || w > 127) return false;
                    piece[i][k] = int8_t(w);
                }
            }
            for (int i = 0; i < 64; ++i)
                if (j%H < Material) {
                    if (m.king[0][i][j] != (j < H ? 0 : 127) || m.king[1][i][j]) return false;
                } else opponent[i][k] = m.king[1][i][j];
        }
        for (int k = 0; k < 2; ++k) {
            material[k][0] = material[k][1] = 0;
            for (int i = 0; i < 4; ++i) {
                const auto& row = m.head[0][0][k][i];
                std::copy_n(row+Material,N,head[k][i]);
                for (int j = 0; j < Material; ++j) material[k][i/2] += row[j];
            }
        }
        return true;
    }

    template<int Sign>
    void change(SmallState& s, int side, int type, int square) const {
        static_assert(Sign == 1 || Sign == -1);
        auto& row = piece[type*64+(square^(side*56))];
#if defined(__AVX2__)
        static_assert(2*N % 16 == 0);
        for (int j = 0; j < 2*N; j += 16) {
            auto* p = reinterpret_cast<__m256i*>(s.army[side] + j);
            const auto v = _mm256_loadu_si256(p);
            const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + j));
            const auto delta = _mm256_cvtepi8_epi16(bytes);
            _mm256_storeu_si256(p, Sign == 1 ? _mm256_add_epi16(v,delta) : _mm256_sub_epi16(v,delta));
        }
#else
        for (int j = 0; j < 2*N; ++j) s.army[side][j] += Sign*row[j];
#endif
        s.material[side] += Sign*Cost[type];
    }

    using Input=std::conditional_t<Rows==8,Context,PieceContext>;
    Model::Output eval(const SmallState& s, Input c) const {
        int index;
        if constexpr (Rows==8) index=c.phase;
        else index=c.row();
        int16_t x[2][2*N];
        for (int p = 0; p < 2; ++p) {
            const int side = c.turn^p;
            auto& row = opponent[c.king[side^1]^(side*56)];
            for (int j = 0; j < 2*N; ++j)
                x[p][j] = std::clamp<int16_t>(s.army[side][j]+row[j],0,127);
        }
        int16_t products[4][N];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < N; ++j) products[i][j] = x[i/2][j]*x[i%2][j+N];
        float out[2];
        for (int k = 0; k < 2; ++k) {
            int32_t sum = 0;
            for (int p = 0; p < 2; ++p)
                sum += 127*std::min<int>(127,s.material[c.turn^p])*material[k][p];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < N; ++j) sum += products[i][j]*head[k][i][j];
            out[k] = (float(sum)+float(bias[index][c.clock][k]))*scale[k];
        }
        return {out[0],out[1]};
    }
};
using Folded=FoldedTable<8>; // CROSS63a, retained for pre-pair tools and import
using PieceCore=FoldedTable<PieceRows>;
inline void expand(const Folded& old,PieceCore& out) {
    std::memcpy(out.magic,"CROSS63b",8);
    std::memcpy(out.piece,old.piece,sizeof out.piece);
    std::memcpy(out.opponent,old.opponent,sizeof out.opponent);
    std::memcpy(out.head,old.head,sizeof out.head);
    std::memcpy(out.material,old.material,sizeof out.material);
    for (int r=0;r<PieceRows;++r)
        std::memcpy(out.bias[r],old.bias[legacyPhase(r)],sizeof out.bias[r]);
    std::memcpy(out.scale,old.scale,sizeof out.scale);
}
static_assert(sizeof(SmallState) == 900);
static_assert(sizeof(Folded) == 107672);
static_assert(sizeof(PieceCore) == 126072);
}  // namespace crossed
