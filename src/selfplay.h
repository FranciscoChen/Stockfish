// SPDX-License-Identifier: GPL-3.0-or-later
// Training mode: selfplay games streamed for the trainers (selfplay.cpp).
#ifndef SELFPLAY_H_INCLUDED
#define SELFPLAY_H_INCLUDED

#include <string>

#include "syzygy/tbprobe.h"
#include "types.h"

namespace Stockfish {

struct SelfPlayConfig {
    int         sims    = 32;  // visits the root has when a move is played, a reused tree's included
    int         frcPct  = 50;  // % of games from a random double Chess960 start (each side its own back rank)
    int         threads = 1;   // games played at once, an engine each
    std::string netFile;       // value and policy, reloaded before a game when the file changed
    int         noise  = 0;    // % of the root's priors that is Dirichlet noise (AlphaZero: 25)
    int         alpha  = 30;   // its concentration, x100 (AlphaZero, chess: 30)
    int         sample = 0;    // the first moves of a game (both sides counted) chosen in proportion to their visits (AlphaZero: 30)
    bool        zero   = false; // AlphaZero's move: `sims` simulations after the root's own, those kept from the last tree included, chosen among all visited moves
    u64         games  = 0;    // 0: forever
    u64         seed   = 1;
    int         men    = 7;    // the tables end a game at this many pieces; above it they only serve the search
    int         stop   = 0;    // a game still open at this many pieces or fewer is handed over unfinished (0: never)
    int         finish = -1;   // a file descriptor with such games: they are played to their end before new ones
    int         hashMB = 256;  // Hash, shared equally by the engines
    Tablebases::Options tbOptions;
};

void selfplay(const SelfPlayConfig& config);

}  // namespace Stockfish

#endif
