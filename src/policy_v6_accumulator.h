// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>

#include "types.h"

namespace Stockfish::Policy {

// Compare the cost in feature rows. Each perspective has its own king
// bucket, orientation and auxiliary features, but shares the board diff.
template<class Frame, class Index>
void update_sums(const Frame& before, const Frame& now, bool initialized, int pieces,
                 const i8* weights, std::array<std::array<i16, 128>, 2>& sums, Index index) {
    std::array<int, 64> changed;
    int count = 0, changedRows = 0;
    if (initialized)
        for (int s = 0; s < 64; ++s)
            if (before.board[s] != now.board[s])
            {
                changed[count++] = s;
                changedRows += (before.board[s] != NO_PIECE) + (now.board[s] != NO_PIECE);
            }

    constexpr int Aux = 12, PieceFeatures = 16 * 12 * 64, Width = 128, Block = 16;
    for (int c = 0; c < 2; ++c)
    {
        bool rebuild = !initialized || before.flip[c] != now.flip[c]
                    || before.bucket[c] != now.bucket[c];
        if (!rebuild)
        {
            int delta = changedRows, full = pieces;
            for (int a = 0; a < Aux; ++a)
            {
                delta += before.auxiliary[c][a] != now.auxiliary[c][a];
                full += now.auxiliary[c][a];
            }
            if (!delta)
                continue;
            rebuild = delta >= full;
        }

        std::array<const i8*, 64 + Aux> added, removed;
        int adds = 0, subs = 0;
        if (rebuild)
        {
            for (int s = 0; s < 64; ++s)
                if (now.board[s] != NO_PIECE)
                    added[adds++] = weights + Width * index(c, now.board[s], s, now);
        }
        else
            for (int i = 0; i < count; ++i)
            {
                const int s = changed[i];
                if (before.board[s] != NO_PIECE)
                    removed[subs++] = weights + Width * index(c, before.board[s], s, before);
                if (now.board[s] != NO_PIECE)
                    added[adds++] = weights + Width * index(c, now.board[s], s, now);
            }
        for (int a = 0; a < Aux; ++a)
        {
            bool old = !rebuild && before.auxiliary[c][a];
            if (old == now.auxiliary[c][a])
                continue;
            const i8* row = weights + Width * (PieceFeatures + a);
            if (old)
                removed[subs++] = row;
            else
                added[adds++] = row;
        }

        // Each block stays local across all feature-row operations.
        for (int j = 0; j < Width; j += Block)
        {
            std::array<i16, Block> lanes{};
            if (!rebuild)
                std::copy_n(sums[c].data() + j, Block, lanes.begin());
            for (int r = 0; r < subs; ++r)
                for (int k = 0; k < Block; ++k)
                    lanes[k] -= removed[r][j + k];
            for (int r = 0; r < adds; ++r)
                for (int k = 0; k < Block; ++k)
                    lanes[k] += added[r][j + k];
            std::copy(lanes.begin(), lanes.end(), sums[c].begin() + j);
        }
    }
}
}  // namespace Stockfish::Policy
