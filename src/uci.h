// SPDX-License-Identifier: GPL-3.0-or-later
// chessil UCI front end. The static helpers keep the names the imported
// Stockfish code (position, evaluate, nnue_misc) calls.
#ifndef UCI_H_INCLUDED
#define UCI_H_INCLUDED

#include <string>

#include "types.h"

namespace Stockfish {

class Position;

class UCIEngine {
   public:
    static int         to_cp(Value v, const Position& pos);
    static std::string square(Square s);
    static std::string move(Move m, bool chess960 = false);
    static Move        to_move(const Position& pos, std::string str);
    // Stockfish's fitted model: win probability, per mille, of internal value v.
    static double win_rate_model(Value v, const Position& pos);  // win probability, unrounded
};

void uci_loop(int argc, char* argv[]);

}  // namespace Stockfish

#endif
