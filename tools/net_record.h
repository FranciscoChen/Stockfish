// SPDX-License-Identifier: GPL-3.0-or-later
// One training position for net_train, 32 bytes: the board, the side to move,
// the rule-50 counter and the value target, written by net_prep.
#pragma once
#include <algorithm>
#include <cstdint>

#include "../src/attacks.h"
#include "../src/bitboard.h"

namespace Stockfish::Net {

enum TBSource : uint8_t {
    SEARCH  = 0,  // BT4 search value (test80 root W/D/L)
    LOCAL   = 1,  // local Syzygy WDL
    ONLINE  = 2,  // lichess tablebase category
    PENDING = 3,  // eligible for the online tablebase, not asked yet: search value meanwhile
};

struct Record {
    uint64_t occ;         // occupied squares, white's view
    uint8_t  nib[16];     // the pieces in square order, colour * 8 + type (PAWN..KING), 4 bits each
    uint8_t  stmRule50;   // side to move << 7 | min(rule50, 127)
    uint8_t  tb;          // TBSource
    uint8_t  result;      // game result for the side to move: 0 loss, 1 draw, 2 win
    uint8_t  pliesLeft;   // min(plies left, 255)
    uint16_t w, l;        // target win and loss for the side to move, x 65535
};
static_assert(sizeof(Record) == 32);

// The board of a record: pieces by colour and type (index PAWN..KING).
struct Board {
    Bitboard by[2][7] = {};
    Bitboard occ = 0;
    int      stm = 0, rule50 = 0;
    Board() = default;
    explicit Board(const Record& r) : occ(r.occ), stm(r.stmRule50 >> 7), rule50(r.stmRule50 & 127) {
        int i = 0;
        for (Bitboard b = r.occ; b; ++i)
        {
            const Square s = pop_lsb(b);
            const int    p = (r.nib[i / 2] >> (4 * (i & 1))) & 15;
            by[p >> 3][p & 7] |= square_bb(s);
        }
    }
    Bitboard all(int c) const { return by[c][1] | by[c][2] | by[c][3] | by[c][4] | by[c][5] | by[c][6]; }

    // Attack maps of colour c by piece type (index PAWN..KING).
    void attacks(int c, Bitboard (&m)[7]) const {
        m[PAWN] = c == WHITE ? pawn_attacks_bb<WHITE>(by[c][PAWN]) : pawn_attacks_bb<BLACK>(by[c][PAWN]);
        for (int t = KNIGHT; t <= KING; ++t)
        {
            Bitboard a = 0;
            for (Bitboard b = by[c][t]; b;)
                a |= Attacks::attacks_bb(PieceType(t), pop_lsb(b), occ);
            m[t] = a;
        }
    }

    // THREATS2 of side `us` (32): their piece types (pawn..queen) that we attack
    // with a cheaper piece type, or attack while they do not defend them.
    int threats2(int us) const {
        Bitboard our[7], their[7];
        attacks(us, our);
        attacks(!us, their);
        return threats2(us, our, their);
    }
    // The same from both sides' attack maps.
    int threats2(int us, const Bitboard (&our)[7], const Bitboard (&their)[7]) const {
        Bitboard theirAll = 0, ourAll = 0;
        for (int t = PAWN; t <= KING; ++t)
            theirAll |= their[t], ourAll |= our[t];
        const Bitboard cheaper[5] = {0, our[PAWN], our[PAWN], our[PAWN] | our[KNIGHT] | our[BISHOP],
                                     our[PAWN] | our[KNIGHT] | our[BISHOP] | our[ROOK]};
        int mask = 0;
        for (int t = 0; t < 5; ++t)
            if (by[!us][t + PAWN] & ((ourAll & ~theirAll) | cheaper[t]))
                mask |= 1 << t;
        return mask;
    }

    // IMBALANCE (2916): knights, bishops, rooks (0, 1, 2+) and queen presence of both sides.
    int imbalance(int us) const {
        const auto two = [&](int t, int c) { return std::min(popcount(by[c][t]), 2); };
        const int them = !us;
        return ((((two(KNIGHT, us) * 3 + two(BISHOP, us)) * 3 + two(KNIGHT, them)) * 3 + two(BISHOP, them)) * 9
                + two(ROOK, us) * 3 + two(ROOK, them)) * 4 + bool(by[us][QUEEN]) * 2 + bool(by[them][QUEEN]);
    }

    int fifty() const { return std::min(rule50, 99); }
};

}  // namespace Stockfish::Net
