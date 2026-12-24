// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "folded.h"
#include "records.h"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace astra63 {

// CRPLACE1 extends the input matrix of Race. The file stores one signed
// row per fact, then optionally three unsigned responses per piece count.
template<int Width> struct PlacementWeights {
    enum : uint32_t { Files = 1, Kings = 2, Pawns = 4, ByRole = 8, ByCount = 16 };
    static constexpr uint32_t Families = Files | Kings | Pawns;
    static constexpr int PerSide = 16;
    uint32_t flags = 0;
    int8_t   columns[2 * PerSide][Width]{};
    uint8_t  response[crossed::PieceRows][3]{};

    static bool validFlags(uint32_t f) {
        return f == 0 || ((f & Families) && !(f & ~(Families | ByRole | ByCount))
                          && (!(f & ByCount) || (f & ByRole)));
    }

    // Called after the ordinary affine transform and before clipping. Use
    // the same passers, attack estimates and board as the two existing heads.
    void add(const Stockfish::Net::Board& b, Stockfish::Bitboard passed, const float* facts,
             int row, float contactAdvantage, float (&hidden)[Width]) const {
        using namespace Stockfish;
        const auto* gains = response[row];
        uint32_t active = flags & Families;
        if (flags & ByCount) {
            if (!gains[0]) active &= ~Files;
            if (!gains[1]) active &= ~Kings;
            if (!gains[2]) active &= ~Pawns;
        }
        if (!active || !(b.by[WHITE][PAWN] | b.by[BLACK][PAWN]))
            return;

        // Discount the evidence of a single route when a capture, check
        // or another freely advancing pawn can change the race.
        const float tempo = 1.f + 3 * facts[17] + 2 * facts[18] + .5f * facts[19];
        const float force = 4 * facts[5] + 2 * facts[6] + 4 * facts[7];
        float extra = std::max(0.f, force - 2);
        float dilution;
        if (flags & ByRole) {
            const int white = popcount((b.by[WHITE][PAWN] << 8) & ~b.occ);
            const int black = popcount((b.by[BLACK][PAWN] >> 8) & ~b.occ);
            extra += std::max(0, white - 1) + std::max(0, black - 1);
            dilution = 1.f / (tempo * (1.f + .5f * extra * extra));
        } else
            dilution = 1.f / (tempo * (1.f + .25f * extra));

        const auto distance = [](int a, int d) {
            return std::max(std::abs(a / 8 - d / 8), std::abs(a % 8 - d % 8));
        };
        // Order the input halves by the Contacts prediction when requested.
        // Always accumulate the resulting columns in their stored order.
        const int first = b.stm ^ int((flags & ByRole) && contactAdvantage < 0);
        for (int side : {0, 1}) {
            const int c = first ^ side;
            const auto& us = b.by[c];
            const auto& them = b.by[c ^ 1];
            auto pawns = us[PAWN];
            if (!pawns)
                continue;

            const auto own = us[ROOK] | us[QUEEN], enemy = them[ROOK] | them[QUEEN];
            const int king = lsb(us[KING]), other = lsb(them[KING]);
            const auto supported = c ? pawn_attacks_bb<BLACK>(pawns) : pawn_attacks_bb<WHITE>(pawns);
            const float unit = dilution / popcount(pawns);
            float x[PerSide]{};
            int lo = 7, hi = 0;
            while (pawns) {
                const Square sq = pop_lsb(pawns);
                const int next = int(sq) + (c == WHITE ? 8 : -8);
                const int file = file_of(sq);
                const Bitboard pawn = square_bb(sq);
                const Bitboard below = file_bb(sq) & (pawn - 1);
                const Bitboard above = file_bb(sq) & ~(below | pawn);
                const Bitboard front = c == WHITE ? above : below;
                const float w = unit * ((pawn & passed) ? 1.f : .5f);

                if ((active & Files) && (own | enemy)) {
                    // The rook attack stops at the first blocker on each ray.
                    const auto ray = Attacks::attacks_bb(ROOK, sq, b.occ);
                    const Bitboard back = c == WHITE ? below : above;
                    x[0] += w * bool(own & ray & back);
                    x[1] += w * bool(enemy & ray & back);
                    x[2] += w * bool(own & ray & front);
                    x[3] += w * bool(enemy & ray & front);
                }
                if (active & Kings) {
                    const int a = distance(king, next), d = distance(other, next);
                    const int goal = (c == WHITE ? 56 : 0) + file;
                    x[4] += w * (a == 1);
                    x[5] += w * (d == 1);
                    x[6] += w * (d - a) * .25f;
                    x[7] += w * (distance(other, goal) - distance(king, goal)) * .25f;
                    x[8] += w * bool(front & them[KING]);
                    x[9] += w * (distance(king, sq) == 1);
                }
                if (active & Pawns) {
                    lo = std::min(lo, file);
                    hi = std::max(hi, file);
                    x[10] += w * bool(pawn & supported);
                    x[11] += w * bool(front & them[PAWN]);
                    x[12] += w * bool((Bitboard(1) << next) & b.occ);
                    x[13] += w * (file == 0 || file == 7);
                    x[14] += w * ((int(sq) ^ (56 * c)) / 8 - 3) * .25f;
                }
            }
            if (active & Pawns)
                x[15] = (hi - lo) * .25f * dilution;

            for (int i = 0; i < PerSide; ++i) {
                float v = x[i];
                if (!v)
                    continue;
                if (flags & ByCount)
                    v *= gains[i < 4 ? 0 : i < 10 ? 1 : 2] * (1.f / 128);
                v *= 1.f / 512;
                const auto& weights = columns[side * PerSide + i];
                for (int j = 0; j < Width; ++j)
                    hidden[j] += v * weights[j];
            }
        }
    }
};

}  // namespace astra63
