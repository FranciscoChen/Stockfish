// SPDX-License-Identifier: GPL-3.0-or-later
// What train_tee sends the trainers: positions in 32 bytes (enough to rebuild
// the board, castling rights, Chess960 included, and en passant), and policy
// samples: a game position with its search's root visits.
#pragma once
#include <cstdint>
#include <cstring>
#include <string>

#include "../src/position.h"
#include "net_record.h"

namespace Stockfish::Train {

constexpr int Moves = 64;  // moves kept per policy sample, the most likely in the target

struct Pos {
    u64 occ;
    u8  nib[16];    // pieces in square order, colour * 8 + type, 4 bits each
    u8  stmRule50;  // side to move << 7 | min(rule50, 127)
    u8  ep;         // en passant square, 64 if none
    u16 castle;     // per right (W OO, W OOO, B OO, B OOO) 4 bits: 8 | rook file, 0 if none
    u32 pad;
};
static_assert(sizeof(Pos) == 32);

struct PolicySample {
    Pos pos;
    u16 move[Moves];  // Move::raw(), 0 for none
    u32 count[Moves];  // the target, in proportion
};
static_assert(sizeof(PolicySample) == 416);

inline void encode(const Position& p, Pos& out) {
    std::memset(&out, 0, sizeof out);
    out.occ = p.pieces();
    int i   = 0;
    for (Bitboard b = out.occ; b; ++i)
    {
        const Piece pc = p.piece_on(pop_lsb(b));
        out.nib[i / 2] |= u8((color_of(pc) * 8 + type_of(pc)) << (4 * (i & 1)));
    }
    out.stmRule50 = u8(p.side_to_move() << 7 | std::min(p.rule50_count(), 127));
    out.ep        = p.ep_square() == SQ_NONE ? 64 : u8(p.ep_square());
    const CastlingRights rights[] = {WHITE_OO, WHITE_OOO, BLACK_OO, BLACK_OOO};
    for (int r = 0; r < 4; ++r)
        if (p.can_castle(rights[r]))
            out.castle |= u16((8 | file_of(p.castling_rook_square(rights[r]))) << (4 * r));
}

// The position as a FEN with Shredder castling (rook files): load it with
// Position::set(fen, true), which reads standard positions as well.
inline std::string fen(const Pos& p) {
    char board[64];
    std::memset(board, 0, 64);
    int i = 0;
    for (Bitboard b = p.occ; b; ++i)
    {
        const int sq = pop_lsb(b), pc = (p.nib[i / 2] >> (4 * (i & 1))) & 15;
        board[sq]    = " PNBRQK"[pc & 7];
        if (pc >= 8)
            board[sq] = char(board[sq] - 'A' + 'a');
    }
    std::string s;
    for (int r = 7; r >= 0; --r)
    {
        int empty = 0;
        for (int f = 0; f < 8; ++f)
            if (!board[r * 8 + f])
                ++empty;
            else
            {
                if (empty) s += char('0' + empty), empty = 0;
                s += board[r * 8 + f];
            }
        if (empty) s += char('0' + empty);
        if (r) s += '/';
    }
    s += (p.stmRule50 >> 7) ? " b " : " w ";
    std::string castling;
    for (int r = 0; r < 4; ++r)
        if (const int c = (p.castle >> (4 * r)) & 15; c & 8)
            castling += char((r < 2 ? 'A' : 'a') + (c & 7));
    s += castling.empty() ? "-" : castling;
    s += p.ep == 64 ? std::string(" -") : " " + std::string{char('a' + p.ep % 8), char('1' + p.ep / 8)};
    s += " " + std::to_string(p.stmRule50 & 127) + " 1";
    return s;
}

// Chess960 start position n (0..959, Scharnagl; 518 standard), Shredder castling;
// with nb, double Chess960: black's back rank from start position nb.
// Selfplay starts its games from it.
inline std::string chess960_rank(int n) {  // white's back rank, a to h
    char rank[9] = "........";
    auto place   = [&](int k, char piece) {
        for (int f = 0; f < 8; ++f)
            if (rank[f] == '.' && k-- == 0)
            {
                rank[f] = piece;
                return;
            }
    };
    rank[2 * (n % 4) + 1] = 'B', n /= 4;
    rank[2 * (n % 4)] = 'B', n /= 4;
    place(n % 6, 'Q'), n /= 6;
    static const int knights[10][2] = {{0, 1}, {0, 2}, {0, 3}, {0, 4}, {1, 2}, {1, 3}, {1, 4}, {2, 3}, {2, 4}, {3, 4}};
    place(knights[n][1], 'N'), place(knights[n][0], 'N');
    place(0, 'R'), place(0, 'K'), place(0, 'R');
    return rank;
}

inline std::string chess960_fen(int n, int nb = -1) {
    const std::string white = chess960_rank(n), rb = chess960_rank(nb < 0 ? n : nb);
    std::string       black = rb, castling;
    for (auto& c : black)
        c = char(c - 'A' + 'a');
    for (int f = 7; f >= 0; --f)
        if (white[f] == 'R') castling += char('A' + f);
    for (int f = 7; f >= 0; --f)
        if (rb[f] == 'R') castling += char('a' + f);
    return black + "/pppppppp/8/8/8/8/PPPPPPPP/" + white + " w " + castling + " - 0 1";
}

// The NNUE trainer's record of a position; the caller sets the target.
inline Net::Record record(const Pos& p) {
    Net::Record r{};
    r.occ = p.occ;
    std::memcpy(r.nib, p.nib, 16);
    r.stmRule50 = p.stmRule50;
    return r;
}

}  // namespace Stockfish::Train
