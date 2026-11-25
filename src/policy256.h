// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <array>

#include "movegen.h"
#include <vector>
#include "position.h"
#include "policy_dot.h"

namespace Stockfish {
class Policy256 {
   public:
    static constexpr int ShortlistSize = 8;

   private:
    static constexpr int half = 128;
    struct Net {
        std::vector<i16> weights, bias, output;
    };
    struct Frame {
        std::array<Piece, 64>                board{};
        std::array<int, 2>                   flip{}, bucket{};
        std::array<std::array<bool, 12>, 2>  auxiliary{};
        std::array<std::array<i32, half>, 2> sums{};
    };
    struct CachedRows {
        Key                              key   = 0;
        int                              count = 0;
        std::array<Move, ShortlistSize>  moves;
        std::array<float, ShortlistSize> logits;
    };
    std::array<CachedRows, 512> rowCache{};
    static const Net&           embedded_weights();
    const Net*                  net   = nullptr;
    u64                         spent = 0;
    Frame                       previous;
    bool                        initialized = false;
    static int                  index(int c, Piece p, int s, const Frame& frame) {
        const int relative = (int(color_of(p)) != c) * 6 + int(type_of(p)) - 1;
        return frame.bucket[c] * 768 + relative * 64 + (s ^ frame.flip[c]);
    }
    static void describe(const Position& pos, Frame& f) {
        f.board     = pos.piece_array();
        f.auxiliary = {};
        for (int c = 0; c < 2; ++c)
        {
            int       king   = int(pos.square<KING>(Color(c))) ^ (c == BLACK ? 56 : 0);
            const int mirror = (king % 8 >= 4) ? 7 : 0;
            f.flip[c]        = (c == BLACK ? 56 : 0) ^ mirror;
            king ^= mirror;
            f.bucket[c] = (king / 8) * 2 + (king % 8) / 2;
            for (int opponent = 0; opponent < 2; ++opponent)
                for (int wing = 0; wing < 2; ++wing)
                {
                    const int actualWing = wing ^ bool(mirror);
                    auto      right      = CastlingRights(1 << ((c ^ opponent) * 2 + actualWing));
                    f.auxiliary[c][opponent * 2 + wing] = pos.can_castle(right);
                }
            if (pos.ep_square() != SQ_NONE)
                f.auxiliary[c][4 + ((int(pos.ep_square()) ^ f.flip[c]) % 8)] = true;
        }
    }
    template<int Sign>
    void add(Frame& f, int c, int feature) const {
        const i16* row = net->weights.data() + feature * half;
        int        j   = 0;
#if defined(USE_AVX2)
        for (; j + 8 <= half; j += 8)
        {
            auto       sum = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&f.sums[c][j]));
            const auto delta =
              _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + j)));
            if constexpr (Sign > 0)
                sum = _mm256_add_epi32(sum, delta);
            else
                sum = _mm256_sub_epi32(sum, delta);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&f.sums[c][j]), sum);
        }
#endif
        for (; j < half; ++j)
            f.sums[c][j] += Sign * int(row[j]);
    }
    void refresh(Frame& f, int c) const {
        for (int j = 0; j < half; ++j)
            f.sums[c][j] = net->bias[j];
        for (int s = 0; s < 64; ++s)
            if (f.board[s] != NO_PIECE)
                add<1>(f, c, index(c, f.board[s], s, f));
        for (int a = 0; a < 12; ++a)
            if (f.auxiliary[c][a])
                add<1>(f, c, 12288 + a);
    }

   public:
    void begin_search() {
        net   = &embedded_weights();
        spent = 0;
    }

    bool available() const { return net && !net->weights.empty(); }

    void clear_cache() {
        for (auto& entry : rowCache)
            entry.count = 0;
    }

    // Reuse raw logits, never the search-dependent ordering or LMR decision.
    // A different shortlist at the same position can request just its missing rows.
    bool score(const Position& pos, const ExtMove* moves, int n, float* logits, u64 nodes) {
        assert(n >= 2 && n <= ShortlistSize);
        const Key key   = pos.key();
        auto&     entry = rowCache[key % rowCache.size()];
        ExtMove   missing[ShortlistSize];
        int       indices[ShortlistSize], count = 0;
        const int cached = entry.key == key ? entry.count : 0;
        for (int i = 0; i < n; ++i)
        {
            const auto end = entry.moves.begin() + cached;
            const auto it  = std::find(entry.moves.begin(), end, static_cast<Move>(moves[i]));
            if (it != end)
                logits[i] = entry.logits[it - entry.moves.begin()];
            else
            {
                indices[count]   = i;
                missing[count++] = moves[i];
            }
        }
        if (!count)
            return true;

        const u64 cost = 256 * (8 + count);
        if (spent + cost > 4096 * (1 + nodes / 256))
            return false;
        spent += cost;

        float fresh[ShortlistSize];
        score_uncached(pos, missing, count, fresh);
        for (int j = 0; j < count; ++j)
            logits[indices[j]] = fresh[j];

        entry.key   = key;
        entry.count = n;
        for (int i = 0; i < n; ++i)
        {
            entry.moves[i]  = moves[i];
            entry.logits[i] = logits[i];
        }
        return true;
    }

   private:
    // Snapshot deltas work across siblings, transpositions and null moves.
    // Make/unmake, including qsearch, carries no policy bookkeeping.
    void score_uncached(const Position& pos, const ExtMove* moves, int n, float* logits) {
        Frame current;
        describe(pos, current);
        const int           pieces = popcount(pos.pieces());
        std::array<int, 64> changed;
        int                 count = 0;
        if (initialized)
            for (int s = 0; s < 64; ++s)
                if (current.board[s] != previous.board[s])
                    changed[count++] = s;
        for (int c = 0; c < 2; ++c)
        {
            if (!initialized || current.flip[c] != previous.flip[c]
                || current.bucket[c] != previous.bucket[c] || count > pieces / 2)
            {
                refresh(current, c);
                continue;
            }
            current.sums[c] = previous.sums[c];
            for (int i = 0; i < count; ++i)
            {
                int s = changed[i];
                if (previous.board[s] != NO_PIECE)
                    add<-1>(current, c, index(c, previous.board[s], s, previous));
                if (current.board[s] != NO_PIECE)
                    add<1>(current, c, index(c, current.board[s], s, current));
            }
            for (int a = 0; a < 12; ++a)
                if (current.auxiliary[c][a] != previous.auxiliary[c][a])
                {
                    if (current.auxiliary[c][a])
                        add<1>(current, c, 12288 + a);
                    else
                        add<-1>(current, c, 12288 + a);
                }
        }
        initialized        = true;
        previous           = current;
        const int       us = pos.side_to_move(), flip = current.flip[us];
        alignas(32) i16 hidden[256];
        for (int c = 0; c < 2; ++c)
            for (int j = 0; j < half; ++j)
                hidden[c * half + j] = i16(std::clamp(current.sums[us ^ c][j], 0, 4096));
        const i16* stack = net->output.data() + ((pieces - 1) / 8) * 4101 * 256;
        for (int i = 0; i < n; ++i)
        {
            const int row = (int(moves[i].from_sq()) ^ flip) * 64 + (int(moves[i].to_sq()) ^ flip);
            // Ordinary moves share the category logit. It cancels in every difference.
            logits[i] = float(policy_factor_dot(hidden, stack + row * 256, 256)) / 16777216.0f;
        }
    }
};
}
