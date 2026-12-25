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
    static constexpr int Rank = 4;
    static constexpr int Width = 2 * crossed::N;
    static constexpr int Products = 8 * crossed::N;
    static constexpr int Inputs = Products + 31 + 7;
    static constexpr int Escape = 6 * 6 * 2 * 2;
    static constexpr int Threat = Escape + 6 * 4 * 4 * 2;
    static constexpr int King = Threat + 6 * 6 * 2 * 2;
    static constexpr int SquareTo = King + 6 * 8 * 3;
    static constexpr int SquareFrom = SquareTo + 6 * 64;
    static constexpr int Special = SquareFrom + 6 * 64;
    static constexpr int Rows = Special + 8;
    static constexpr int Terms = 7;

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
        int exposure(Square s) const;
    };
    struct Encoder {
        int8_t piece[384][Width];
        int8_t opponent[64][Width];
    } encoder[2];
    struct Head {
        float gain, scale[Rank], offset[Rank], keyScale[Rank];
        int8_t weight[Rank][Inputs];
        int8_t key[Rows][Rank];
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
static_assert(sizeof(MovePolicy::Head) == 4*(1+3*MovePolicy::Rank) +
              MovePolicy::Rank*MovePolicy::Inputs + (MovePolicy::Rank+2)*MovePolicy::Rows);

} // namespace astra63
