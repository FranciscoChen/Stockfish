// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "../../tools/net_record.h"

namespace astra {
using namespace Stockfish;
using Net::Record;

// Check the bounds needed by Net::Board, king orientation and compact ids.
inline bool valid(const Record& r) {
    if (popcount(r.occ) > 32 || r.result > 2 || r.tb > 3 || r.w + r.l > 65536) return false;
    int kings[2]{}, i = 0;
    for (Bitboard b = r.occ; b; ++i) {
        const int sq = pop_lsb(b);
        const int pc = (r.nib[i/2] >> (4*(i&1))) & 15, t = pc & 7;
        if (!t || t > KING || (t == PAWN && (sq < 8 || sq >= 56))) return false;
        kings[pc>>3] += t == KING;
    }
    return kings[0] == 1 && kings[1] == 1;
}
}  // namespace astra
