// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <array>

#include "movegen.h"
#include "nnue/material_stack.h"
#include <vector>
#include "position.h"
#include "policy_v6_accumulator.h"
#include <fstream>
#include <sstream>
#include <string>
#include "policy_v6_dot.h"

namespace Stockfish {
class PolicyV6 {
   public:
    static constexpr int ShortlistSize = 8;

   private:
    static constexpr int half = 128, MoveRows = 1858;
    // Queen-like rays and knight moves in origin/destination order, followed
    // by the three underpromotions for each oriented promotion square pair.
    static int move_row(int from, int to, Move move) {
        struct Map {
            std::array<int, 4096> normal{}, promotion{};
            Map() {
                int row = 0;
                for (int f = 0; f < 64; ++f)
                    for (int t = 0; t < 64; ++t)
                    {
                        int dx = std::abs(f % 8 - t % 8), dy = std::abs(f / 8 - t / 8);
                        if (f != t && (!dx || !dy || dx == dy || dx * dy == 2))
                            normal[64*f+t] = row++;
                    }
                for (int f = 48; f < 56; ++f)
                    for (int t = 56; t < 64; ++t)
                        if (std::abs(f % 8 - t % 8) <= 1)
                        {
                            promotion[64*f+t] = row;
                            row += 3;
                        }
                assert(row == MoveRows);
            }
        };
        static const Map map;
        int pair = 64 * from + to;
        return move.type_of() == PROMOTION && move.promotion_type() != QUEEN
             ? map.promotion[pair] + int(move.promotion_type()) - int(KNIGHT)
             : map.normal[pair];
    }
    struct Net {
        std::vector<i8> weights, output;
        std::vector<i16> bias, phase;
        int inputScale = 0, outputScale = 0;
        bool stacked = false, routedBias = false;
        std::array<u16, 384> biasIndex{};
    };
    struct Frame {
        std::array<Piece, 64>                board{};
        std::array<int, 2>                   flip{}, bucket{};
        std::array<std::array<bool, 12>, 2>  auxiliary{};
    };
    struct CachedRows {
        Key                              key   = 0;
        int                              count = 0;
        std::array<Move, ShortlistSize>  moves;
        std::array<float, ShortlistSize> logits;
    };
    std::array<CachedRows, 512> rowCache{};
    Net                         net;
    std::string                 path;
    u64                         spent = 0;
    // Only feature rows are accumulated here. Even 64 pieces plus all 12
    // auxiliary rows fit in i16. Add the signed network bias in i32 at clipping.
    alignas(64) std::array<std::array<i16, half>, 2> sums;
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
   public:
    static const i8* embedded_weights();

    bool begin_search(const std::string& filename) {
        spent = 0;
        if (filename == path)
            return true;
        Net loaded;
        if (!filename.empty() && filename != "<empty>")
        {
            std::ifstream external;
            std::istringstream embedded;
            if (filename == "<embedded-v6>")
            {
                const auto* data = embedded_weights();
                if (!data)
                    return false;
                embedded.str(std::string(reinterpret_cast<const char*>(data), 3492898));
            }
            else
                external.open(path_from_utf8(filename), std::ios::binary);
            std::istream& file = filename == "<embedded-v6>"
                                   ? static_cast<std::istream&>(embedded)
                                   : static_cast<std::istream&>(external);
            std::array<unsigned char, 16> header{};
            file.read(reinterpret_cast<char*>(header.data()), header.size());
            constexpr char magic[] = "SFPOLI6";
            constexpr char stackedMagic[] = "SFPOL6S";
            loaded.stacked = std::equal(header.begin(), header.begin() + 8, stackedMagic);
            if (!file || (!loaded.stacked && !std::equal(header.begin(), header.begin() + 8, magic)))
                return false;
            auto scale = [&](int offset) {
                unsigned n = header[offset] + 256U * header[offset + 1];
                return header[offset + 2] == 0 && header[offset + 3] == 0 && n && n <= 1024
                       && (n & (n - 1)) == 0 ? int(n) : 0;
            };
            loaded.inputScale = scale(8);
            loaded.outputScale = scale(12);
            if (!loaded.inputScale || !loaded.outputScale)
                return false;
            auto bytes = [&](std::vector<i8>& values, int count) {
                values.resize(count);
                file.read(reinterpret_cast<char*>(values.data()), count);
            };
            auto shorts = [&](std::vector<i16>& values, int count) {
                std::vector<unsigned char> data(2 * count);
                file.read(reinterpret_cast<char*>(data.data()), data.size());
                values.resize(count);
                for (int i = 0; i < count; ++i)
                {
                    int v = data[2*i] + 256 * data[2*i+1];
                    values[i] = i16(v < 32768 ? v : v - 65536);
                }
            };
            int biasCount = 4;
            if (loaded.stacked)
            {
                auto read16 = [&]() {
                    unsigned char b[2]{};
                    file.read(reinterpret_cast<char*>(b), 2);
                    return int(b[0]) + 256 * b[1];
                };
                biasCount = read16();
                if (biasCount < 1 || biasCount > 388)
                    return false;
                for (unsigned i = 0; i < loaded.biasIndex.size(); ++i)
                {
                    int idx = read16();
                    if (!file || idx >= biasCount)
                        return false;
                    loaded.biasIndex[i] = u16(idx);
                    loaded.routedBias |= idx != int((i % 192) / 48);
                }
            }
            bytes(loaded.weights, 12300 * half);
            shorts(loaded.bias, half);
            bytes(loaded.output, (loaded.stacked ? 4 : 1) * MoveRows * 256);
            shorts(loaded.phase, biasCount * MoveRows);
            if (!file || file.peek() != std::char_traits<char>::eof())
                return false;
        }
        net = std::move(loaded);
        path = filename;
        initialized = false;
        clear_cache();
        return true;
    }

    bool available() const { return !net.weights.empty(); }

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
        Policy::update_sums(previous, current, initialized, pieces, net.weights.data(), sums, index);
        initialized        = true;
        previous           = current;
        const int       us = pos.side_to_move(), flip = current.flip[us];
        if (net.inputScale <= 127)
            score_rows<u8>(moves, n, logits, pos, pieces, us, flip);
        else
            score_rows<i16>(moves, n, logits, pos, pieces, us, flip);
    }

    template<typename Activation>
    void score_rows(const ExtMove* moves, int n, float* logits, const Position& pos,
                    int pieces, int us, int flip) const {
        alignas(64) Activation hidden[256];
        for (int c = 0; c < 2; ++c)
            for (int j = 0; j < half; ++j)
                hidden[c * half + j] = Activation(std::clamp(sums[us ^ c][j] + net.bias[j], 0, net.inputScale));
        const int phase = (pieces - 1) / 8;
        const i8* head = net.output.data() + (net.stacked ? phase * MoveRows * 256 : 0);
        int bias = phase;
        if (net.routedBias)
        {
            const int material = Eval::NNUE::material_stack_index(pos, pieces);
            bias = net.biasIndex[material + 192 * !pos.pieces(ROOK, QUEEN)];
        }
        const i16* offsets = net.phase.data() + bias * MoveRows;
        const float divisor = float(net.inputScale * net.outputScale);
        for (int i = 0; i < n; ++i)
        {
            int row = move_row(int(moves[i].from_sq()) ^ flip, int(moves[i].to_sq()) ^ flip, moves[i]);
            const i8* weights = head + row * 256;
            int sum = 0;
            if constexpr (std::is_same_v<Activation, u8>)
                sum = Policy::dot_256(hidden, weights);
            else
                for (int j = 0; j < 256; ++j)
                    sum += hidden[j] * weights[j];
            logits[i] = sum / divisor + offsets[row] / 1024.0f;
        }
    }
};
}
