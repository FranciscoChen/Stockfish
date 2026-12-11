// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "nnue/nnue_architecture.h"
#include "policy_v10.h"
#include "policy_v6_dot.h"

namespace Stockfish::Policy::V11 {

constexpr int InputDim = Eval::NNUE::L1;
constexpr int Rows = 64 + 64 + 6;

template<int Input, int Output>
struct Affine {
    std::array<std::array<i8, Input>, Output> weights;
    std::array<i16, Output> bias;
    int operator()(const u8* x, int row) const {
        return (Policy::dot<Input>(x, weights[row].data()) + bias[row] + 32) >> 6;
    }
};

struct Head {
    Affine<InputDim, 512> first;
    Affine<512, 256> second;
    Affine<256, Rows * 32> projection;
    std::array<i16, 11> flags;
    std::array<i16, 4> promotions;

    struct Context {
        Key key{};
        bool valid{};
        std::array<u8, 256> hidden;
        std::array<bool, Rows> ready;
        std::array<std::array<i16, 32>, Rows> projected;
    };

    void prepare(Context& c, Key key, const u8* x) const {
        std::array<u8, 512> h;
        for (int i = 0; i < 512; ++i)
            h[i] = u8(std::clamp(first(x, i), 0, 127));
        for (int i = 0; i < 256; ++i)
            c.hidden[i] = u8(std::clamp(second(h.data(), i), 0, 127));
        c.ready.fill(false);
        c.key = key;
        c.valid = true;
    }

    const i16* project(Context& c, int row) const {
        if (!c.ready[row])
        {
            for (int j = 0; j < 32; ++j)
                c.projected[row][j] = i16(std::clamp(projection(c.hidden.data(), row * 32 + j), -64, 63));
            c.ready[row] = true;
        }
        return c.projected[row].data();
    }

    int score(Context& c, int pair, unsigned mask, int promotion) const {
        auto from = project(c, pair / 64 % 64);
        auto to = project(c, 64 + pair % 64);
        auto piece = project(c, 128 + pair / 4096);
#ifdef USE_AVX2
        auto sum32 = _mm256_setzero_si256();
        for (int j = 0; j < 32; j += 16)
        {
            auto product = _mm256_mullo_epi16(load_bytes<__m256i>(from + j), load_bytes<__m256i>(piece + j));
            sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(product, load_bytes<__m256i>(to + j)));
        }
        int sum = Eval::NNUE::SIMD::m256_hadd(sum32, 0);
#else
        int sum = 0;
        for (int j = 0; j < 32; ++j)
            sum += from[j] * piece[j] * to[j];
#endif
        for (unsigned j = 0; j < flags.size(); ++j)
            if (mask & (1u << j))
                sum += 32 * flags[j];
        return sum + (promotion ? 32 * promotions[promotion - 1] : 0);
    }
};

inline int pair(const Position& pos, Move m) {
    Color us = pos.side_to_move();
    int flip = (us == BLACK ? 56 : 0) ^ (file_of(pos.square<KING>(us)) >= FILE_E ? 7 : 0);
    return 4096 * (type_of(pos.moved_piece(m)) - PAWN) + 64 * (int(m.from_sq()) ^ flip) + (int(m.to_sq()) ^ flip);
}
inline unsigned flags(const Position& pos, Move m) {
    const Color us = pos.side_to_move();
    const PieceType pt = type_of(pos.moved_piece(m));
    const Square from = m.from_sq(), to = m.type_of() == CASTLING
        ? relative_square(us, m.to_sq() > from ? SQ_G1 : SQ_C1) : m.to_sq();
    const unsigned basic = Quiet::flags(pos, m);
    Bitboard lesser = 0;
    for (int p = PAWN; p < pt; ++p)
        if (pt == KING || PieceValue[p] < PieceValue[pt])
            lesser |= pos.threats_by(PieceType(p));
    const Bitboard file = file_bb(to);
    const Bitboard files = file | shift(file, EAST) | shift(file, WEST);
    const Bitboard ahead = us == WHITE ? (~Rank1BB << (8 * rank_of(to)))
                                       : (~Rank8BB >> (8 * (7 - rank_of(to))));
    return (basic & 1) | (unsigned(bool(lesser & to)) << 1)
         | (unsigned(bool(pos.attackers_to(to, pos.pieces() ^ from) & (pos.pieces(us) ^ from))) << 2)
         | ((basic & 12) << 1) | ((basic & 16) << 1)
         | (unsigned(bool(pos.blockers_for_king(~us) & from)) << 6)
         | ((basic & 32) << 2)
         | (unsigned(pt == PAWN && !pos.capture(m) && !(ahead & files & pos.pieces(~us, PAWN))) << 8)
         | (unsigned(bool(Attacks::attacks_bb(KING, pos.square<KING>(~us), pos.pieces()) & to)) << 9)
         | (unsigned(m.type_of() == PROMOTION) << 10);
}
inline int promotion(Move m) {
    return m.type_of() == PROMOTION ? int(m.promotion_type()) - int(KNIGHT) + 1 : 0;
}

}  // namespace Stockfish::Policy::V11
