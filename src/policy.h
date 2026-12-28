// SPDX-License-Identifier: GPL-3.0-or-later
// Move priors: the policy network, and an opening book.
#ifndef POLICY_H_INCLUDED
#define POLICY_H_INCLUDED

#include <string>

#include "leaf.h"
#include "position.h"

namespace Stockfish {

// Priors over the supplied legal moves, including any book contribution. The
// leaf must stand on the position.
void policy_priors(const Position& pos, const Move* moves, int n, float* out, Leaf& leaf);

// The BT4-it332 policy book (Polyglot, tools/policy-book in chessil.com): raw
// BT4 priors over all legal moves of opening positions up to ply 16. An empty
// path unloads it. Returns false if the file cannot be read.
bool load_policy_book(const std::string& path);

}  // namespace Stockfish

#endif
