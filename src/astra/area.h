// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "../attacks.h"

namespace astra63 {

// The 3x3 area of one side at which the other aims bishops, rooks and queen along a file and a diagonal at once, and what
// in it cannot leave: the king first, then the most valuable prize. All of it on whole boards, no square is visited.
struct Area {
    using Bitboard = Stockfish::Bitboard;
    static constexpr Bitboard A = 0x0101010101010101ull, H = A << 7;
    Bitboard zone = 0, leap = 0, aim = 0;  // the area; from where a knight hits it; from where a pawn hits a pawn in it
    int      mask = 0, men = 0;            // king 16, queen 8, promotion 4, rook 2, minor beside a weak pawn 1; how many aim, from two

    static Bitboard wide(Bitboard x) { x |= (x & ~H) << 1 | (x & ~A) >> 1; return x | x << 8 | x >> 8; }
    static Bitboard leaps(Bitboard x) {
        const Bitboard l1 = (x & ~A) >> 1, l2 = (x & ~(A | A << 1)) >> 2, r1 = (x & ~H) << 1, r2 = (x & ~(H | H >> 1)) << 2, h1 = l1 | r1, h2 = l2 | r2;
        return h1 << 16 | h1 >> 16 | h2 << 8 | h2 >> 8;
    }
    static Bitboard hits(Bitboard p, int c) { return c ? (p & ~A) >> 9 | (p & ~H) >> 7 : (p & ~A) << 7 | (p & ~H) << 9; }
    static Bitboard on(Bitboard x, int c) { return c ? x >> 8 : x << 8; }  // one step ahead
    static Bitboard fill(Bitboard x, int c) { if (c) { x |= x >> 8; x |= x >> 16; return x | x >> 32; } x |= x << 8; x |= x << 16; return x | x << 32; }
    static Bitboard passed(Bitboard mine, Bitboard his, int c) { const Bitboard f = fill(his, 1 - c); return mine & ~(f | hits(f, 1 - c)); }

    // men and hits by [side][type], hits of a side at least once and twice; d the side whose area it is
    template<class Men, class Hits>
    Area(const Men& man, const Hits& by, const Bitboard* one, const Bitboard* two, Bitboard occ, int d) {
        using namespace Stockfish; using namespace Stockfish::Attacks;
        const int o = 1 - d; if (Bitboard x = man[o][BISHOP] | man[o][ROOK] | man[o][QUEEN]; !more_than_one(x) || !(man[o][BISHOP] | man[o][QUEEN]) || !(man[o][ROOK] | man[o][QUEEN])) return;
        Bitboard file = 0, diagonal = 0, n1 = 0, n2 = 0, n3 = 0, n4 = 0;
        for (int j : {BISHOP, ROOK, QUEEN}) for (Bitboard m = man[o][j]; m;) {
            const Square s = pop_lsb(m); Bitboard u = 0;
            if (j != ROOK) { const Bitboard a = attacks_bb(BISHOP, s, occ); diagonal |= u = wide(a | attacks_bb(BISHOP, s, occ & ~a)); }
            if (j != BISHOP) { const Bitboard a = attacks_bb(ROOK, s, occ), x = wide((a | attacks_bb(ROOK, s, occ & ~a)) & file_bb(s)); file |= x; u |= x; }
            n4 |= n3 & u; n3 |= n2 & u; n2 |= n1 & u; n1 |= u;
        }
        Bitboard at = file & diagonal & n2 & 0x007E7E7E7E7E7E00ull; if (!at) return;
        Bitboard own = 0; for (int j = PAWN; j <= KING; ++j) own |= man[d][j];
        const Bitboard P = man[d][PAWN], E = man[o][PAWN], bare = one[o] & ~two[d], light = by[o][PAWN] | by[o][KNIGHT] | by[o][BISHOP], king = wide(man[d][KING]);
        const auto take = [&](Bitboard where, int bit) { if (at & where) at &= where, mask |= bit; };
        if (popcount(king & ~own & ~one[o]) < 2) take(king, 16);
        if (man[d][QUEEN]) { const Bitboard q = man[d][QUEEN], z = wide(q); if (!(by[d][QUEEN] & ~own & ~z & ~(light | by[o][ROOK] | bare)) || (by[d][QUEEN] & own & ~man[d][KING] & bare)) take(z, 8); }
        const Bitboard far = E & (o ? 0xFFFFFFFFFFull : ~0xFFFFFFull);
        if (far) {
            const Bitboard now = passed(far, P, o); Bitboard way = wide(fill(now, o));
            for (Bitboard m = P & fill(wide(far & ~now), o) & wide(at); m;) { const Bitboard w = square_bb(pop_lsb(m)); if (const Bitboard y = passed(far & ~now, P & ~w, o)) way |= wide(fill(y, o)) & wide(w); }
            take(way, 4);
        }
        Bitboard stuck = 0;
        for (Bitboard m = man[d][ROOK] & wide(at); m;) { const Square s = pop_lsb(m); const Bitboard z = wide(square_bb(s)); if (!(attacks_bb(ROOK, s, occ) & ~own & ~z & ~(light | bare))) stuck |= z; }
        take(stuck, 2);
        if (const Bitboard weak = wide(P & ~fill(hits(P, d), d)) & at) {
            stuck = 0;
            for (int j : {KNIGHT, BISHOP}) for (Bitboard m = man[d][j] & wide(weak); m;) { const Square s = pop_lsb(m); const Bitboard z = wide(square_bb(s)); if (!(attacks_bb(PieceType(j), s, occ) & ~own & ~z & ~(by[o][PAWN] | bare))) stuck |= z; }
            take(weak & stuck, 1);
        }
        men = 2; if (at & n3) at &= n3, men = 3; if (men == 3 && (at & n4)) at &= n4, men = 4;
        zone = wide(square_bb(lsb(at))); leap = leaps(zone); aim = hits(zone & P, d);
    }
    int prizes() const { return Stockfish::popcount(Stockfish::Bitboard(mask)); }
    // moves the nearest pawn needs to hit a pawn in the area: 0, 1, 2, or 3 for none; whether a rook's pawn does it
    int march(Bitboard E, Bitboard occ, int o, bool& edge) const {
        Bitboard s = aim;
        for (int k = 0; k < 3; ++k) {
            if (E & s) { edge = E & s & (A | H); return k; }
            const Bitboard b = on(s & ~occ, 1 - o); s |= b | (k ? 0 : on(b & ~occ, 1 - o) & (o ? 0x00FF000000000000ull : 0xFF00ull));
        }
        return 3;
    }
};

}
