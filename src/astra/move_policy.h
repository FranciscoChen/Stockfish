// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <array>
#include <cstdint>
#include "stack.h"
#include "../policy.h"

namespace astra63 {

// The compiled policy table is a fixed intercept. This model learns how
// move preferences change with the board. No value weights or WDL inputs.
struct MovePolicy {
    static constexpr int Rank = 8, Hidden = 32, Lanes = Rank + Hidden;
    static constexpr int Width = 2 * crossed::N;
    static constexpr int Products = 8 * crossed::N;
    static constexpr int Inputs = Products + 31 + 7;
    static constexpr int Escape = 6 * 6 * 2 * 2;
    static constexpr int Threat = Escape + 6 * 4 * 4 * 2;
    static constexpr int King = Threat + 6 * 6 * 2 * 2;
    static constexpr int SquareTo = King + 6 * 8 * 3;
    static constexpr int SquareFrom = SquareTo + 6 * 64;
    static constexpr int Special = SquareFrom + 6 * 64;
    static constexpr int Gain = Special + 8;           // squares the moved piece gains or loses, by piece
    static constexpr int Trade = Gain + 6 * 11;        // the captured piece and its activity against our piece's
    static constexpr int Problems = Trade + 1 + 5 * 5 * 5;  // our men in danger, those the move saves, new ones of his it threatens
    static constexpr int Role = Problems + 4 * 3 * 3 * 2;  // what a piece does here and there, and in a trade what both did
    static constexpr int Line = Role + 2 + 4 * 4 * 4 * 2 + 4 * 4 * 5 * 2 * 2;  // lines to either king it leaves or enters, and what it uncovers
    static constexpr int Rows = Line + 6 * 4 * 4 * 4;
    static constexpr int Terms = 12;

    using Input = std::array<int16_t, Inputs>;
    struct Action {
        int16_t table;                     // 32 units per nat
        uint16_t index[Terms];
    };
    struct Features {
        explicit Features(const Position& p);
        Action operator()(Move m) const;
       private:
        const Position& pos;
        PolicyFeatures table;
        Color us;
        Square king;
        Bitboard attacked, minor, pawns, major, cover;
        Bitboard twice, alone, danger, loose, soft;  // attacked twice; ours without a guard; ours in danger; his in danger; his without a guard
        Bitboard ray[2], slid, zone;  // between our sliders and his king's zone, through any men, and his and ours; what our sliders see
        Bitboard goal[2], chase[2];  // ours, then his: what a piece can be useful against; where the other's pawns can ever attack
        int exposure(Square s) const;
    };
    struct Encoder {
        int8_t piece[384][Width];
        int8_t opponent[64][Width];
    } encoder[2];
    struct Head {
        // Rank lanes multiply the board by the move. In the Hidden lanes board and move add up, and the clipped
        // square of the sum speaks for the move.
        float gain, scale[Lanes], offset[Lanes], keyScale[Lanes], out[Hidden];
        int8_t weight[Lanes][Inputs];
        int8_t key[Rows][Lanes];
        int16_t bias[Rows];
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
static_assert(sizeof(MovePolicy::Head) == 4*(1+3*MovePolicy::Lanes+MovePolicy::Hidden) +
              MovePolicy::Lanes*MovePolicy::Inputs + (MovePolicy::Lanes+2)*MovePolicy::Rows);

} // namespace astra63
