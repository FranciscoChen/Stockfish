// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdlib>

#include "movegen.h"
#include "position.h"
#include "policy_v6_dot.h"

namespace Stockfish {
class PolicyV6 {
   public:
    static constexpr int ShortlistSize = 8;

   private:
    static constexpr int HalfWidth         = 128;
    static constexpr int Width             = 2 * HalfWidth;
    static constexpr int MoveRows          = 1858;
    static constexpr int PieceFeatures     = 16 * 12 * 64;
    static constexpr int AuxiliaryFeatures = 12;
    static constexpr int InputScale        = 64;
    static constexpr int OutputScale       = 32;

    // The frozen export starts with a header and a material-to-bias table.
    // Its four bias rows are zero. The output stride includes underpromotion
    // rows, though the move picker only sends normal quiet moves.
    static constexpr int InputOffset = 18 + 384 * 2;
    static constexpr int BiasOffset = InputOffset + (PieceFeatures + AuxiliaryFeatures) * HalfWidth;
    static constexpr int OutputOffset = BiasOffset + HalfWidth * 2;
    static constexpr int FileSize     = OutputOffset + 4 * MoveRows * (Width + 2);
    static const i8*     embedded_weights();

    static auto make_move_rows() {
        std::array<u16, 64 * 64> rows{};
        u16                      row = 0;
        for (int from = 0; from < 64; ++from)
            for (int to = 0; to < 64; ++to)
            {
                const int dx = std::abs(from % 8 - to % 8);
                const int dy = std::abs(from / 8 - to / 8);
                if (from != to && (dx == 0 || dy == 0 || dx == dy || dx * dy == 2))
                    rows[64 * from + to] = row++;
            }
        return rows;
    }

    struct Frame {
        std::array<Piece, 64>                              board{};
        std::array<int, 2>                                 flip{}, bucket{};
        std::array<std::array<bool, AuxiliaryFeatures>, 2> auxiliary{};
    };
    struct CachedRows {
        Key                              key   = 0;
        int                              count = 0;
        std::array<Move, ShortlistSize>  moves;
        std::array<float, ShortlistSize> logits;
    };
    std::array<CachedRows, 512> rowCache{};
    const i8*                   weights = nullptr;
    u64                         spent   = 0;
    // Only feature rows are accumulated here. Even 64 pieces plus all 12
    // auxiliary rows fit in i16. Add the signed network bias in i32 at clipping.
    alignas(64) std::array<std::array<i16, HalfWidth>, 2> sums;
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
    void add(int c, int feature) {
        const i8* row = weights + InputOffset + feature * HalfWidth;
        for (int j = 0; j < HalfWidth; ++j)
            sums[c][j] += Sign * int(row[j]);
    }
    void refresh(const Frame& f, int c) {
        sums[c].fill(0);
        for (int s = 0; s < 64; ++s)
            if (f.board[s] != NO_PIECE)
                add<1>(c, index(c, f.board[s], s, f));
        for (int a = 0; a < AuxiliaryFeatures; ++a)
            if (f.auxiliary[c][a])
                add<1>(c, PieceFeatures + a);
    }

   public:
    void begin_search() {
        spent   = 0;
        weights = embedded_weights();
    }

    bool available() const { return weights != nullptr; }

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

        const u64 cost = Width * (8 + count);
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
            for (int i = 0; i < count; ++i)
            {
                int s = changed[i];
                if (previous.board[s] != NO_PIECE)
                    add<-1>(c, index(c, previous.board[s], s, previous));
                if (current.board[s] != NO_PIECE)
                    add<1>(c, index(c, current.board[s], s, current));
            }
            for (int a = 0; a < AuxiliaryFeatures; ++a)
                if (current.auxiliary[c][a] != previous.auxiliary[c][a])
                {
                    if (current.auxiliary[c][a])
                        add<1>(c, PieceFeatures + a);
                    else
                        add<-1>(c, PieceFeatures + a);
                }
        }
        initialized        = true;
        previous           = current;
        const int       us = pos.side_to_move(), flip = current.flip[us];
        static_assert(InputScale <= 127 && Width == 256);
        alignas(64) u8 hidden[Width];
        for (int c = 0; c < 2; ++c)
            for (int j = 0; j < HalfWidth; ++j)
            {
                const auto* bias = weights + BiasOffset + 2 * j;
                const int value = sums[us ^ c][j] + u8(bias[0]) + 256 * int(bias[1]);
                hidden[c * HalfWidth + j] = u8(std::clamp(value, 0, InputScale));
            }
        const int         phase    = (pieces - 1) / 8;
        const i8*         head     = weights + OutputOffset + phase * MoveRows * Width;
        static const auto moveRows = make_move_rows();
        for (int i = 0; i < n; ++i)
        {
            const int from = int(moves[i].from_sq()) ^ flip;
            const int to   = int(moves[i].to_sq()) ^ flip;
            const i8* row  = head + moveRows[64 * from + to] * Width;
            logits[i] = Policy::dot_256(hidden, row) / float(InputScale * OutputScale);
        }
    }
};
}  // namespace Stockfish
