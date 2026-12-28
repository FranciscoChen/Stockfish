// SPDX-License-Identifier: GPL-3.0-or-later
// Astra's value network as Stockfish's evaluation: one unbounded logit, atanh(win - loss).
#pragma once
#include <memory>
#include "position.h"
#include "types.h"
namespace Stockfish {
class AstraEval {
   public:
    AstraEval();
    ~AstraEval();
    void  reset();
    void  push();
    void  pop();
    Value evaluate(const Position& pos);
    int   logit(const Position& pos);  // in 1 / 8192

   private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}
