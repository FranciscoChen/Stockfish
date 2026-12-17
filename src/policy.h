// SPDX-License-Identifier: GPL-3.0-or-later
// Move priors: a BT4-distilled additive table. A move's logit is the sum of
// six int8 lookups (32 units per logit). The engine and the trainer
// (tools/policy_train.cpp) share PolicyFeatures, so they index identically.
#ifndef POLICY_H_INCLUDED
#define POLICY_H_INCLUDED

#include <array>
#include <string>

#include "bitboard.h"
#include "position.h"
#include "types.h"

namespace Stockfish {

// Everything is from the side to move's view (ranks flipped for Black).
// Lookups 0-4 are the L5 quiet table, laid out as its raw 180 KiB file;
// lookup 5 adds what captures and promotions need.
class PolicyFeatures {
   public:
    static constexpr int Lookups = 6;
    static constexpr int Kinds   = 14;  // quiet, capture P..Q, promotion N..Q, capture-promotion N..Q
    static constexpr int Size    = 184320 + 4 * 6 * Kinds * 2 * 64;  // 227,328 bytes

    explicit PolicyFeatures(const Position& p) :
        pos(p),
        us(p.side_to_move()),
        flip(us == WHITE ? 0 : 56),
        phase((p.count<ALL_PIECES>() - 1) / 8),
        theirKing(384 * (int(p.square<KING>(~us)) ^ flip)),
        cover(us == WHITE ? pawn_attacks_bb<WHITE>(p.pieces(us, PAWN))
                          : pawn_attacks_bb<BLACK>(p.pieces(us, PAWN))),
        // Enemy attacks by piece type, cached by the position.
        enemy{p.threats_by(PAWN), p.threats_by(KNIGHT), p.threats_by(BISHOP), p.threats_by(ROOK),
              p.threats_by(QUEEN)} {}

    std::array<int, Lookups> operator()(Move m) const {
        const bool   castle = m.type_of() == CASTLING;
        const Square to     = castle ? relative_square(us, m.to_sq() > m.from_sq() ? SQ_G1 : SQ_C1)
                                     : m.to_sq();
        const int piece  = type_of(pos.moved_piece(m)) - PAWN;
        const int src    = 64 * piece + (int(m.from_sq()) ^ flip);
        const int t      = int(to) ^ flip, dst = 64 * piece + t;
        const int a      = risk(m.from_sq()), b = risk(to);
        const int danger = (a & 3) + 4 * bool(a & 60);
        const int group  = 6 * phase + piece;
        return {64 * (384 * phase + src) + t,
                98304 + theirKing + dst,
                122880 + 64 * src + a,
                147456 + 64 * dst + b,
                172032 + 512 * group + 64 * danger + b,
                184320 + 64 * (2 * (Kinds * group + kind(m, castle)) + pos.gives_check(m)) + b};
    }

   private:
    // Which enemy piece types attack s, and whether our pawns defend it.
    int risk(Square s) const {
        return bool(enemy[0] & s) + 2 * bool(cover & s) + 4 * bool(enemy[1] & s)
             + 8 * bool(enemy[2] & s) + 16 * bool(enemy[3] & s) + 32 * bool(enemy[4] & s);
    }
    int kind(Move m, bool castle) const {
        const int victim = castle                           ? 0
                         : m.type_of() == EN_PASSANT        ? 1
                         : pos.empty(m.to_sq())             ? 0
                                                            : type_of(pos.piece_on(m.to_sq())) - PAWN + 1;
        if (m.type_of() == PROMOTION)
            return 6 + (m.promotion_type() - KNIGHT) + 4 * bool(victim);
        return victim;
    }

    const Position& pos;
    const Color     us;
    const int       flip, phase, theirKing;
    const Bitboard  cover;
    const Bitboard  enemy[5];
};

// Fills out[i] with the prior of moves[i]; the priors sum to 1. Positions in
// the BT4 policy book get BT4's own priors, others the table's.
void policy_priors(const Position& pos, const Move* moves, int n, float* out);

// The BT4-it332 policy book (Polyglot, tools/policy-book in chessil.com): raw
// BT4 priors over all legal moves of opening positions up to ply 16. An empty
// path unloads it. Returns false if the file cannot be read.
bool load_policy_book(const std::string& path);

}  // namespace Stockfish

#endif
