// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <array>
#include <cstdlib>

#include "position.h"

namespace Stockfish::Policy::Quiet {

constexpr int Rows = 3758;
constexpr int FlagCount = 7;

inline bool candidate(const Position& pos, Move move) {
    return move.type_of() != PROMOTION && !pos.capture(move);
}

inline int row(const Position& pos, Move move) {
    // Enumerate only realizable piece/from/to geometries. Castling uses the
    // raw king-to-rook move, so include all horizontal king pairs on rank one.
    static const auto mapping = [] {
        std::array<i16, 6 * 4096> map;
        map.fill(-1);
        int next = 0;
        for (int piece = PAWN; piece <= KING; ++piece)
            for (int from = 0; from < 64; ++from)
                for (int to = 0; to < 64; ++to)
                {
                    if (from == to)
                        continue;
                    const int dx = std::abs(to % 8 - from % 8);
                    const int rank = from / 8;
                    const int dr = to / 8 - rank, dy = std::abs(dr);
                    const bool ray = !dx || !dy;
                    const bool valid[] = {
                      !dx && rank >= 1 && rank <= 5 && (dr == 1 || (rank == 1 && dr == 2)),
                      dx * dy == 2, dx == dy, ray, ray || dx == dy,
                      (dx <= 1 && dy <= 1) || (rank == 0 && to / 8 == 0)};
                    if (valid[piece - PAWN])
                        map[(piece - PAWN) * 4096 + 64 * from + to] = i16(next++);
                }
        assert(next == Rows);
        return map;
    }();
    const Color us = pos.side_to_move();
    const int flip = (us == BLACK ? 56 : 0) ^ (file_of(pos.square<KING>(us)) >= FILE_E ? 7 : 0);
    const int piece = type_of(pos.moved_piece(move)) - PAWN;
    const int result = mapping[piece * 4096 + 64 * (int(move.from_sq()) ^ flip) + (int(move.to_sq()) ^ flip)];
    assert(result >= 0);
    return result;
}

inline unsigned flags(const Position& pos, Move move) {
    const Color us = pos.side_to_move();
    const Square from = move.from_sq();
    const Square to = move.type_of() == CASTLING
                    ? relative_square(us, move.to_sq() > from ? SQ_G1 : SQ_C1)
                    : move.to_sq();
    const Bitboard threats = pos.threats_by(ALL_PIECES);
    const PieceType piece = type_of(pos.moved_piece(move));
    Bitboard targets = 0, cheaper = 0;
    if (move.type_of() == NORMAL)
    {
        const Bitboard occupied = (pos.pieces() ^ square_bb(from)) | to;
        const Bitboard attacks = piece == PAWN ? Attacks::attacks_bb(PAWN, to, us)
                                              : Attacks::attacks_bb(piece, to, occupied);
        targets = attacks & pos.pieces(~us) & ~pos.pieces(KING);
        constexpr std::array<PieceType, 5> types{PAWN, KNIGHT, BISHOP, ROOK, QUEEN};
        for (PieceType target : types)
            if (piece == KING || PieceValue[target] < PieceValue[piece])
                cheaper |= pos.pieces(target);
    }
    // "Undefended" uses the cached enemy attack map from before the move.
    return unsigned(bool(pos.threats_by(PAWN) & to))
         | (unsigned(bool(threats & to)) << 1)
         | (unsigned(bool(threats & from)) << 2)
         | (unsigned(bool(pos.blockers_for_king(us) & from)) << 3)
         | (unsigned(pos.gives_check(move)) << 4)
         | (unsigned(bool(targets & ~threats)) << 5)
         | (unsigned(bool(targets & cheaper)) << 6);
}

}  // namespace Stockfish::Policy::Quiet
