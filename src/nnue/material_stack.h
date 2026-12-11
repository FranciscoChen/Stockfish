// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "../position.h"

namespace Stockfish::Eval::NNUE {

inline constexpr int MaterialBandShift = 2;
inline constexpr int material_band(int pieces, int shift = MaterialBandShift) {
    return (pieces - 1) >> shift;
}

inline int material_stack_index(const Position& pos, int pieces) {
    const Color stm    = pos.side_to_move();
    const int   band   = material_band(pieces);
    const int   queens = 2 * bool(pos.pieces(stm, QUEEN)) + bool(pos.pieces(~stm, QUEEN));

    // Pawn layout: 0 if pawns stand on both board halves, 1 if on one half only, 2 if there are no pawns
    constexpr Bitboard QueenSide = FileABB | FileBBB | FileCBB | FileDBB;
    const Bitboard     pawns     = pos.pieces(PAWN);
    const int          layout    = !pawns ? 2 : (pawns & QueenSide) && (pawns & ~QueenSide) ? 0 : 1;

    // Officers are the pieces other than pawns and kings
    const auto officers = [&](Color c) {
        return popcount(pos.pieces(c) & ~pos.pieces(PAWN, KING));
    };
    const bool many = std::max(officers(WHITE), officers(BLACK)) >= 2;

    return ((band * 4 + queens) * 3 + layout) * 2 + many;
}

}  // namespace Stockfish::Eval::NNUE
