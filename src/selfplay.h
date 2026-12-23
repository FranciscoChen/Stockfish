// SPDX-License-Identifier: GPL-3.0-or-later
// Training mode: selfplay games streamed for the trainers (selfplay.cpp).
#pragma once
#ifdef CHESSIL_SELFPLAY

    #include <string>

    #include "types.h"

namespace Stockfish {

struct SelfPlayConfig {
    int         sims        = 32;     // simulations per move
    int         frcPct      = 50;     // % of games from a random double Chess960 start (each side its own back rank)
    int         threads     = 1;      // games played at once
    std::string policyFile;           // reloaded before a game when it changed
    std::string netFile;              // net_train's net.bin, likewise; none: values 0
    u64         games = 0;            // 0: forever
    u64         seed  = 1;
    bool        check = false;        // compare every leaf value with the trainer's own path
    bool        reuse = true;         // keep the played move's subtree for the next search
    float       noise     = 0.25f;    // Dirichlet(0.3) noise's weight in the root's priors
    int         hashMB    = 256;      // Hash: the games' trees, shared equally (about 8 KB a node); pruned when full
    int         valuesMB = 64;        // the network values cache, shared by the threads
};

void        selfplay(const SelfPlayConfig& config);
std::string chess960_fen(int n);

}  // namespace Stockfish

#endif
