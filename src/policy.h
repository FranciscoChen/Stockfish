// SPDX-License-Identifier: GPL-3.0-or-later
// Move priors for MCTS expansion.
#ifndef POLICY_H_INCLUDED
#define POLICY_H_INCLUDED

#include "types.h"

namespace Stockfish {

class Position;

// Fills out[i] with the prior of moves[i]; the priors sum to 1.
// Quiet moves: the BT4-distilled L5 table. Captures and promotions: SEE and
// victim value, placed relative to the best quiet move. Checks get a bonus.
void policy_priors(const Position& pos, const Move* moves, int n, float* out);

}  // namespace Stockfish

#endif
