// SPDX-License-Identifier: GPL-3.0-or-later
// The part of Stockfish's RootMove that the Syzygy root ranking reads and writes.
#ifndef ROOTMOVE_H_INCLUDED
#define ROOTMOVE_H_INCLUDED

#include <array>
#include <vector>

#include "types.h"

namespace Stockfish::Search {

struct RootMove {
    explicit RootMove(Move m) :
        pv{m} {}
    bool operator==(const Move& m) const { return pv[0] == m; }

    std::array<Move, 1> pv;  // Ranking needs only the root move.
    int                 tbRank  = 0;
    Value               tbScore = VALUE_ZERO;
};

using RootMoves = std::vector<RootMove>;

}  // namespace Stockfish::Search

#endif
