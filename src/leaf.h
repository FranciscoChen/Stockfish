// SPDX-License-Identifier: GPL-3.0-or-later
// Leaf evaluation: a quiescence search over the Astra pair's win/draw/loss
// (the value net phase 2 trains), or over Stockfish's NNUE mapped to WDL.
#ifndef LEAF_H_INCLUDED
#define LEAF_H_INCLUDED

#include <memory>
#include <string>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "nnue/network.h"
#include "nnue/nnue_accumulator.h"
#include "position.h"
#include "types.h"
#include "astra/stack.h"

namespace Stockfish {

// Probabilities for the side to move.
struct WDL {
    float w, d, l;
    float q() const { return w - l; }
};

using AstraWeights = astra63::PairWeights;
// The pair leaves are valued by: the embedded one, one loaded from a file
// (UCI AstraPair), or none (<none>: Stockfish's NNUE). False if the file is unusable.
// A game keeps the pair it began with (Engine::new_game) while another is loaded.
bool load_astra(const std::string& file);
std::shared_ptr<const AstraWeights> astra();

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

// One per search thread. Moves go through do_move/undo_move so the NNUE
// accumulators, or the pair's states, follow the board incrementally: a
// playout only updates the plies where its path differs from the previous one.
class Leaf {
   public:
    explicit Leaf(const Eval::NNUE::Network& network);

    void reset(const Position& pos, const AstraWeights* pair) {
        if (pair != weights) std::fill(seen.begin(), seen.end(), Seen{});
        accumulators->reset();
        weights = pair;
        depth   = 0;
        set_board(0, pos);
    }
    void do_move(Position& pos, Move m) {
        Dirties& dirties = accumulators->push(pos);
        pos.do_move(m, pos.gives_check(m), dirties);
        set_board(++depth, pos);
    }
    void undo_move(Position& pos, Move m) {
        pos.undo_move(m);
        accumulators->pop();
        --depth;
    }

    // Available to a policy sharing this game's Pair embeddings. A value
    // cache hit can leave this ply's accumulators unmaterialized.
    const astra63::PairState& ensure_pair_state();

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
    WDL   qsearch(Position& pos, float alpha, float beta, int ply, int qply);
    WDL   leaf_value(const Position& pos);
    WDL   net_value(const Position& pos);
    void  set_board(int i, const Position& pos);

    // The pair's boards and states by depth below the search root; a state
    // is computed when first needed, from the deepest ready one above it.
    std::vector<Net::Board>          boards;
    std::vector<astra63::PairState>  states;
    std::vector<char>                ready;
    struct Seen { u64 key = 0; WDL value; };
    static constexpr usize Seens = 16384;
    std::vector<Seen>                seen;
    u64                              seenKey = 0;
    int                              depth   = 0;
    const AstraWeights*              weights = nullptr;

    const Eval::NNUE::Network&                   network;
    std::unique_ptr<Eval::NNUE::AccumulatorStack>  accumulators;
    std::unique_ptr<Eval::NNUE::AccumulatorCaches> caches;
};

// Stockfish's calibrated cp -> WDL model, for the side to move.
WDL to_wdl(Value v, const Position& pos);

// Key for leaf values: the position and its 50-move count, which evaluate() scales by.
inline u64 value_key(const Position& pos) {
    return pos.key() ^ (u64(pos.rule50_count()) * 0x9E3779B97F4A7C15ULL);
}

}  // namespace Stockfish

#endif
