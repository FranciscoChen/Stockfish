// SPDX-License-Identifier: GPL-3.0-or-later
// Move priors from the Astra policy or a BT4-distilled additive table.
// The table sums six int8 lookups (32 units per logit). The engine and the trainer
// (tools/policy_train.cpp) share PolicyFeatures, so they index identically.
#ifndef POLICY_H_INCLUDED
#define POLICY_H_INCLUDED

#include <array>
#include <memory>
#include <string>

#include "attacks.h"
#include "bitboard.h"
#include "position.h"
#include "types.h"

namespace astra63 {
struct MovePolicy;
}

namespace Stockfish {

class Leaf;

// The squares each piece can move to from each square, by the side to move,
// and where that piece's run of slots starts in lookup 0: a move indexes only
// destinations it can reach, so no slot is unreachable.
inline constexpr auto PolicyReach = []() constexpr {
    struct {
        Bitboard to[6][64];
        u16      offset[6][64];
        int      size;
    } r{};
    int offset = 0;
    for (int piece = 0; piece < 6; ++piece)
        for (int s = 0; s < 64; ++s)
        {
            Bitboard b = 0;
            if (piece == 0)
            {
                if (s >= 8 && s < 56)
                    b = Attacks::PseudoAttacks[WHITE][s] | Bitboard(1) << (s + 8)
                      | (s < 16 ? Bitboard(1) << (s + 16) : 0);
            }
            else
                b = Attacks::PseudoAttacks[piece + PAWN][s] | (piece == 5 && s == 4 ? 0x44 : 0);  // castling to c1/g1
            r.to[piece][s]     = b;
            r.offset[piece][s] = u16(offset);
            for (; b; b &= b - 1)
                ++offset;
        }
    r.size = offset;
    return r;
}();

// Everything is from the side to move's view (ranks flipped for Black).
// Lookups 0-4 are the L5 quiet table's features, lookup 5 adds what captures
// and promotions need. Only slots some legal move can index are stored.
class PolicyFeatures {
   public:
    static constexpr int Lookups = 6;
    static constexpr int Kinds   = 14;  // quiet, capture P..Q, promotion N..Q, capture-promotion N..Q
    static constexpr int PieceKinds = Kinds + 5 * 6;  // only pawns promote
    // Phase buckets (by piece count) of lookups 0, 1 and 3; the others use 4.
#ifndef POLICY_PHASES
    #define POLICY_PHASES 16, 1, 3
#endif
    static constexpr int Phases[3] = {POLICY_PHASES};
    static constexpr int L0 = (Phases[0] * PolicyReach.size + 63) / 64 * 64;  // phase x piece x from x reachable to
    static constexpr int L1 = L0, L2 = L1 + Phases[1] * 24576, L3 = L2 + 24576;
    static constexpr int L4 = L3 + Phases[2] * 24576, L5 = L4 + 12288;
    static constexpr int Size = L5 + 4 * PieceKinds * 2 * 64;

    explicit PolicyFeatures(const Position& p) :
        pos(p),
        us(p.side_to_move()),
        flip(us == WHITE ? 0 : 56),
        pieces(p.count<ALL_PIECES>() - 1),
        phase(pieces / 8),
        theirKing(384 * (int(p.square<KING>(~us)) ^ flip)),
        cover(us == WHITE ? pawn_attacks_bb<WHITE>(p.pieces(us, PAWN))
                          : pawn_attacks_bb<BLACK>(p.pieces(us, PAWN))),
        // Enemy attacks by piece type, cached by the position.
        enemy{p.threats_by(PAWN), p.threats_by(KNIGHT), p.threats_by(BISHOP), p.threats_by(ROOK),
              p.threats_by(QUEEN)} {}

    std::array<int, Lookups> operator()(Move m) const { return indices(m, pos.gives_check(m)); }

    std::array<int, Lookups> indices(Move m, bool check) const {
        const bool   castle = m.type_of() == CASTLING;
        const Square to     = castle ? relative_square(us, m.to_sq() > m.from_sq() ? SQ_G1 : SQ_C1)
                                     : m.to_sq();
        const int piece  = type_of(pos.moved_piece(m)) - PAWN;
        const int src    = 64 * piece + (int(m.from_sq()) ^ flip);
        const int t      = int(to) ^ flip, dst = 64 * piece + t;
        const int a      = risk(m.from_sq()), b = risk(to);
        const int danger = (a & 3) + 4 * bool(a & 60);
        const int group  = 6 * phase + piece;
        const int from   = int(m.from_sq()) ^ flip;
        const int row    = piece ? Kinds + 6 * (piece - 1) + kind(m, castle) : kind(m, castle);
        return {bucket(0) * PolicyReach.size + PolicyReach.offset[piece][from]
                  + popcount(PolicyReach.to[piece][from] & ((Bitboard(1) << t) - 1)),
                L1 + 24576 * bucket(1) + theirKing + dst,
                L2 + 64 * src + a,
                L3 + 24576 * bucket(2) + 64 * dst + b,
                L4 + 512 * group + 64 * danger + b,
                L5 + 64 * (2 * (PieceKinds * phase + row) + check) + b};
    }

   private:
    int bucket(int i) const { return pieces * Phases[i] / 32; }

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
    const int       flip, pieces, phase, theirKing;
    const Bitboard  cover;
    const Bitboard  enemy[5];
};

// A successful load affects new games. <none> restores the policy table.
bool load_astra_policy(const std::string& path);
std::shared_ptr<const astra63::MovePolicy> astra_policy();

// Priors over the supplied legal moves, including any book contribution.
// Supply a leaf only when its accumulators use the policy's piece rows.
void policy_priors(const Position& pos, const Move* moves, int n, float* out,
                   const astra63::MovePolicy* model = nullptr, Leaf* shared = nullptr);

// Replaces the embedded table with a raw table file (policy_train's table.bin,
// the same int8 layout). Returns false, changing nothing, if the file is not a
// whole table. Searches may be running: they go on with the new one.
bool load_policy_table(const std::string& path);

// The BT4-it332 policy book (Polyglot, tools/policy-book in chessil.com): raw
// BT4 priors over all legal moves of opening positions up to ply 16. An empty
// path unloads it. Returns false if the file cannot be read.
bool load_policy_book(const std::string& path);

}  // namespace Stockfish

#endif
