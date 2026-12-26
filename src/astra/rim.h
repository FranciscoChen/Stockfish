// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "area.h"

namespace astra63 {

// Edge mate: a king against a side of the board with no square away from it, and a rook or queen that can check him along that side and takes the squares left. In a corner both sides count, and a threat along each has rows of its own: one defender seldom holds both. Rows for the king of c.
struct Rim {
    static constexpr int Kinds = 5, Worst = Kinds * 3 * 2 * 3, Rows = Worst + Kinds * Kinds * 2;
    template<class Board> static Stockfish::Bitboard cover(const Board& b, int o, Stockfish::Bitboard gone, Stockfish::Bitboard occ) {
        using namespace Stockfish; using namespace Stockfish::Attacks;
        Bitboard r = Area::hits(b.by[o][PAWN] & ~gone, o);
        for (int j = KNIGHT; j <= KING; ++j) for (Bitboard m = b.by[o][j] & ~gone; m;) r |= attacks_bb(PieceType(j), pop_lsb(m), occ);
        return r;
    }
    // The worst check: 0 none, 1 two men or more can take the piece, 2 one can, 3 none, but one can step in and is covered there, 4 one can only step in to be taken, 5 mate. box: his own men stand in front of him, 1 a pawn, knight or bishop takes a square there, 2 only heavier men do.
    template<class Board, class Sight> static int worst(const Board& b, const Sight& v, int c, int& box, int& other) {
        using namespace Stockfish; using namespace Stockfish::Attacks;
        constexpr Bitboard A = 0x0101010101010101ull; static constexpr Bitboard side[4] = {0xFFull, A, A << 7, 0xFFull << 56};
        const int o = 1 - c; const Square k = lsb(b.by[c][KING]); const Bitboard K = square_bb(k), near = attacks_bb(KING, k), own = b.all(c); int most = 0; box = other = 0;  // other: the check along the second side of a corner
        for (const Bitboard E : side) {
            const Bitboard away = near & ~E & ~own; if (!(E & K) || (away & ~v.one[o])) continue;
            int how = 0;
            for (int i = 0; i < v.n[o]; ++i) {
                const auto& x = v.piece[o][i]; if (x.type != ROOK && x.type != QUEEN) continue;
                for (Bitboard m = x.reach & E & ~b.all(o) & attacks_bb(ROOK, k, b.occ ^ x.at); m;) {
                    const Square t = pop_lsb(m); const Bitboard T = square_bb(t), X = square_bb(x.at), O = (b.occ ^ X) | T;
                    const Bitboard rest = cover(b, o, X, O ^ K);
                    if ((near & ~own & ~T & ~(rest | attacks_bb(PieceType(x.type), t, O ^ K))) || (cover(b, c, T, O) & b.by[o][KING])) continue;
                    const Bitboard way = between_bb(t, k) & ~K; int take = 2 * bool(near & T & ~rest) + popcount(Area::hits(T, o) & b.by[c][PAWN]); int step = 0;  // 1 the man who steps in is lost, 2 he is covered
                    for (int n = 0; n < v.n[c]; ++n) { const auto& y = v.piece[c][n]; if (y.type == KING || y.at == t) continue; const Bitboard z = attacks_bb(PieceType(y.type), y.at, O); take += bool(z & T); 
                        for (Bitboard w = z & way; w && step < 2;) {
                            const Square u = pop_lsb(w); const Bitboard U = square_bb(u);
                            step = (near & U & ~rest) || (cover(b, c, T | square_bb(y.at) | K, (O ^ y.at) | U) & U) ? 2 : 1;
                        }
                    }
                    if (const Bitboard P = b.by[c][PAWN] & ~T, on = Area::on(P, c) & way; on && !step) step = cover(b, c, T | K | Area::on(on, o), O ^ Area::on(on, o) ^ on) & on ? 2 : 1;  // a pawn that promotes steps in
                    how = std::max(how, take > 1 ? 1 : take ? 2 : step ? 5 - step : 5);
                }
            }
            other = std::max(other, std::min(how, most));
            if (how > most) most = how, box = !away ? 0 : away & (v.by[o][PAWN] | v.by[o][KNIGHT] | v.by[o][BISHOP]) ? 1 : 2;
        }
        return most;
    }
    // The side to move can check like this, and only the full test is left to do.
    template<class Board> static bool near(const Board& b) {
        using namespace Stockfish; using namespace Stockfish::Attacks;
        constexpr Bitboard A = 0x0101010101010101ull, Border = A | A << 7 | 0xFFull | 0xFFull << 56;
        const int o = b.stm; const Bitboard K = b.by[1 - o][KING]; if (!(K & Border)) return false;
        const Bitboard to = attacks_bb(ROOK, lsb(K), b.occ) & Border & ~b.all(o);
        for (int j : {ROOK, QUEEN}) for (Bitboard m = b.by[o][j]; m;) if (attacks_bb(PieceType(j), pop_lsb(m), b.occ) & to) return true;
        return false;
    }
    template<class Board, class Sight, class F> static void rows(const Board& b, const Sight& v, int c, bool me, F add) {
        using namespace Stockfish; static constexpr int val[7] = {0, 1, 3, 3, 5, 9, 0};
        int box, other, up = 0; const int how = worst(b, v, c, box, other); if (!how) return;
        for (int j = PAWN; j <= QUEEN; ++j) up += val[j] * (popcount(b.by[c][j]) - popcount(b.by[1 - c][j]));
        add((((how - 1) * 3 + box) * 2 + me) * 3 + (up < -1 ? 0 : up < 2 ? 1 : 2));
        if (other) add(Worst + ((how - 1) * Kinds + other - 1) * 2 + me);
    }
};

}
