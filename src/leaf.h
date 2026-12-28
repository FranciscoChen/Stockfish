// SPDX-License-Identifier: GPL-3.0-or-later
// Leaf evaluation: a quiescence search over the value network, whose one
// unbounded number is the logit of win - loss.
#ifndef LEAF_H_INCLUDED
#define LEAF_H_INCLUDED

#include <memory>
#include <string>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "astra/policy.h"
#include "position.h"
#include "types.h"

namespace Stockfish {

// Probabilities for the side to move.
struct WDL {
    float w, d, l;
    float q() const { return w - l; }
};

// Value and policy, always loaded together: the policy reads the value's layers.
struct Nets {
    trial::ValueWeights  value;
    trial::PolicyWeights policy;
};
// The networks in use: the embedded ones, or a file's (UCI Nets). False, changing
// nothing, if the file is unusable. A game keeps the networks it began with
// (Engine::new_game) while others are loaded.
bool load_nets(const std::string& file);
std::shared_ptr<const Nets> nets();

// Material-only dead positions. Two knights can still mate with cooperation.
inline bool insufficient_material(const Position& pos) {
    if (pos.pieces(PAWN, ROOK, QUEEN))
        return false;
    const Bitboard bishops = pos.pieces(BISHOP);
    if (!more_than_one(bishops | pos.pieces(KNIGHT)))
        return true;
    constexpr Bitboard dark = 0xaa55aa55aa55aa55ULL;
    return !pos.pieces(KNIGHT) && (!(bishops & dark) || !(bishops & ~dark));
}

// One per search thread. Moves go through do_move/undo_move; the armies follow
// the board from the nearest ready ply when a value is first asked for.
class Leaf {
   public:
    Leaf();

    void reset(const Nets* n) {
        if (n != weights) std::fill(seen.begin(), seen.end(), Seen{});
        weights = n;
        depth   = 0;
        ready[depth] = 0;
    }
    void do_move(Position& pos, Move m) {
        pos.do_move(m);
        ++depth;
        ready[depth] = 0;
    }
    void undo_move(Position& pos, Move m) {
        pos.undo_move(m);
        --depth;
    }

    // The policy's score of each move, in units of 1 / PolicyUnit.
    static constexpr float ValueUnit = 8192, PolicyUnit = 2048;
    void policy(const Position& pos, const Move* moves, int n, int* out);

    // Quiescence value of pos for the side to move; ply is the distance from
    // the search root and bounds the total depth. When a move beats standing
    // pat, bestChild is the resulting value for the next side to move.
    // A standalone child gets one more ply, so reuse requires an untruncated search.
    WDL evaluate(Position& pos, int ply);
    Move best = Move::none();
    WDL  bestChild{};
    bool childReusable = false;

    u64 qnodes = 0, valued = 0;  // quiescence nodes, and the leaves they valued

    // Captures into tables of up to tbCardinality men are valued exactly, as the
    // tree's nodes are; without rule50, wins beyond the 50-move rule count as wins.
    int  tbCardinality = 0;
    bool rule50        = true;

   private:
    WDL  search(Position& pos, float alpha, float beta, int ply, int qply);
    WDL  value(const Position& pos);
    int  think(const Position& pos);  // the value network; leaves its layers and maps in context

    std::vector<trial::State> states;  // by depth below the search root
    std::vector<char>         ready;
    trial::Context            context;
    struct Seen { u64 key = 0; WDL value; };
    static constexpr usize Seens = 16384;
    std::vector<Seen> seen;
    int               depth   = 0;
    const Nets*       weights = nullptr;
};

// Key for leaf values: the position and its 50-move count, which evaluate() scales by.
inline u64 value_key(const Position& pos) {
    return pos.key() ^ (u64(pos.rule50_count()) * 0x9E3779B97F4A7C15ULL);
}

}  // namespace Stockfish

#endif
