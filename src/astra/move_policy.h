// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <array>
#include <cstdint>
#include "stack.h"
#include "../policy.h"

#ifndef HIDDEN
#define HIDDEN 128
#endif
namespace astra63 {

// The compiled policy table is a fixed intercept. This model learns how
// move preferences change with the board. No value weights or WDL inputs.
struct MovePolicy {
    static constexpr int Rank = 8, Hidden = HIDDEN, Lanes = Rank + Hidden;
    static constexpr int Width = 2 * crossed::N;
    static constexpr int Products = 8 * crossed::N;
    static constexpr int Inputs = Products + 31 + 7;
    // What a move is, by row: the piece, what it takes, check and whether it loses material; where to and from; castling,
    // en passant and promotion; our men in danger, those the move saves, new ones of his it threatens; the attacks on other
    // men it gains and loses; the cheapest men of both sides behind the square it goes to and the one it leaves.
    static constexpr int SquareTo = 6 * 6 * 2 * 2, SquareFrom = SquareTo + 6 * 64, Special = SquareFrom + 6 * 64,
                         Problems = Special + 8, Gained = Problems + 4 * 3 * 3 * 2, Lost = Gained + 6 * 6 * 2 * 32,
                         BehindTo = Lost + 6 * 6 * 2 * 32, BehindFrom = BehindTo + 6 * 7 * 7, Rows = BehindFrom + 6 * 7 * 7;
    static constexpr int Most = 24;  // rows a move: 5, what a queen can gain and lose, 2
    static constexpr int Quads = (Inputs + 3) / 4;

    struct alignas(32) Input : std::array<uint8_t, 4 * Quads> {};  // 126 = one
    struct Action {
        int16_t table;                     // 32 units per nat
        int16_t n;
        uint16_t index[Most];
    };
    struct Features {
        explicit Features(const Position& p);
        Action operator()(Move m) const;
       private:
        const Position& pos;
        PolicyFeatures table;
        Color us;
        Bitboard attacked, pawns, major, cover, before;
        Bitboard twice, alone, danger, loose, soft;  // attacked twice; ours without a guard; ours in danger; his in danger; his without a guard
        // Facts of a square the moves share, worked out once, when first asked for: all men that reach it, and what stands on it reaches.
        mutable Bitboard known = 0, seen = 0;
        mutable Bitboard reached[64], reach[64];
        Bitboard reaching(Square s) const;
        Bitboard hits(PieceType x, Color c, Square s) const;
        int cheapest(Bitboard men) const;
    };
    struct Encoder {
        int8_t piece[384][Width];
        int8_t opponent[64][Width];
    } encoder[2];
    struct Head {
        // Rank lanes multiply the board by the move. In the Hidden lanes board and move add up, and the clipped
        // square of the sum speaks for the move.
        float gain, scale[Lanes], offset[Lanes], keyScale[Lanes], out[Hidden];
        int8_t weight[Quads][Lanes][4];    // four board numbers at a time, for all lanes
        struct alignas(16) Row { int8_t key[Lanes]; int16_t bias; } row[Rows];
    } head;

    void copy_encoder(const PairWeights& pair);
    bool shares(const PairWeights& pair) const;
    void inputs(const Position&, const PairState*, Input&) const;
    void logits(const Position&, const PairState*, const Move*, int n, float*) const;
    bool load(const char* path);
    bool decode(const void* data, size_t n);  // a policy file's bytes
    bool save(const char* path) const;
};
static_assert(sizeof(MovePolicy::Encoder) == 100352);


} // namespace astra63
