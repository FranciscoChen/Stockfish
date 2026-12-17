// SPDX-License-Identifier: GPL-3.0-or-later
// Leaf evaluation: NNUE quiescence search, mapped to win/draw/loss.
#ifndef LEAF_H_INCLUDED
#define LEAF_H_INCLUDED

#include <memory>

#include "nnue/network.h"
#include "nnue/nnue_accumulator.h"
#include "position.h"
#include "types.h"

namespace Stockfish {

// Probabilities for the side to move.
struct WDL {
    float w, d, l;
    float q() const { return w - l; }
};

// One per search thread. Moves go through do_move/undo_move so the NNUE
// accumulators follow the board incrementally: a playout only updates the
// plies where its path differs from the previous one.
class Leaf {
   public:
    explicit Leaf(const Eval::NNUE::Network& network);

    void reset() { accumulators->reset(); }
    void do_move(Position& pos, Move m) {
        Dirties& dirties = accumulators->push(pos);
        pos.do_move(m, pos.gives_check(m), dirties);
    }
    void undo_move(Position& pos, Move m) {
        pos.undo_move(m);
        accumulators->pop();
    }

    // Quiescence value of pos for the side to move; ply is the distance from
    // the search root and bounds the total depth. When a move beats standing
    // pat, best is that move and bestChild the value it leads to, exact at the
    // root of the search, for the side to move after it; otherwise none.
    WDL evaluate(Position& pos, int ply);
    Move best = Move::none();
    WDL  bestChild{};

    u64 qnodes = 0;

   private:
    Value qsearch(Position& pos, Value alpha, Value beta, int ply, int qply);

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
