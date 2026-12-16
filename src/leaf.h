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
    // the search root and bounds the total depth.
    WDL evaluate(Position& pos, int ply);

    u64 qnodes = 0;

   private:
    Value qsearch(Position& pos, Value alpha, Value beta, int ply, int qply);

    const Eval::NNUE::Network&                   network;
    std::unique_ptr<Eval::NNUE::AccumulatorStack>  accumulators;
    std::unique_ptr<Eval::NNUE::AccumulatorCaches> caches;
};

// Stockfish's calibrated cp -> WDL model, for the side to move.
WDL to_wdl(Value v, const Position& pos);

}  // namespace Stockfish

#endif
