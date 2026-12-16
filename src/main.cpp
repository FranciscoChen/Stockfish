// SPDX-License-Identifier: GPL-3.0-or-later
// chessil: a CPU Monte Carlo tree search chess engine built from Stockfish
// (board, move generation, NNUE, Syzygy), Lc0 (search) and a BT4-distilled
// policy table. See README.md and AUTHORS.
#include <iostream>

#include "uci.h"

int main(int argc, char* argv[]) {
    std::cout << "chessil by the chessil developers (see AUTHORS)" << std::endl;
    Stockfish::uci_loop(argc, argv);
    return 0;
}
