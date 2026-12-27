// SPDX-License-Identifier: GPL-3.0-or-later
// The Astra pair as Stockfish's evaluation: win - loss as one logit, atanh(win - loss), in Stockfish's units.
#pragma once
#include <memory>
#include "position.h"
#include "types.h"
namespace Stockfish {
struct PairEval {
    PairEval();
    ~PairEval();
    void reset(const Position& pos);
    void push(const Position& pos);  // after the move
    void pop();
    int  value(const Position& pos);
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}
