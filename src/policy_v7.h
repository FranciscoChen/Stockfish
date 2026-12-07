// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <array>
#include <fstream>
#include <streambuf>
#include <string>
#include <vector>

#include "movegen.h"
#include "nnue/layers/affine_transform.h"
#include "nnue/material_stack.h"
#include "policy_v7_dot.h"
#include "position.h"

namespace Stockfish {

class PolicyV7 {
   public:
    static constexpr int ShortlistSize = 8;

   private:
    static constexpr int Features = 128, MoveRows = 1858, Rows = 8 * MoveRows;
    static constexpr int EmbeddedSize = 16 + Rows * (Features + sizeof(i16));
    static const i8* embedded_weights();

    class PolicyBuffer: public std::streambuf {
       public:
        explicit PolicyBuffer(const i8* bytes) {
            if (bytes)
            {
                auto* data = const_cast<char*>(reinterpret_cast<const char*>(bytes));
                setg(data, data, data + EmbeddedSize);
            }
        }
    };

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
    // The value output has one row. Its weight index maps canonical feature
    // order to the native SIMD order of the final activation buffer.
    static constexpr int activation_index(int i) {
        return Eval::NNUE::Layers::AffineTransform<Features, 1>::get_weight_index(i);
    }

    static int oriented_row(const Position& pos, Move m) {
        const Color us = pos.side_to_move();
        const int flip = (us == BLACK ? 56 : 0) ^ (file_of(pos.square<KING>(us)) >= FILE_E ? 7 : 0);
        return move_row(int(m.from_sq()) ^ flip, int(m.to_sq()) ^ flip, m);
    }
    struct Net {
        u64              trunkId = 0;
        std::vector<i8>  output;
        std::vector<i16> offsets;
    };
    struct CachedRows {
        Key                              key   = 0;
        int                              count = 0;
        std::array<Move, ShortlistSize>  moves;
        std::array<float, ShortlistSize> logits;
    };
    std::array<CachedRows, 512> rowCache{};
    struct EvalFeatures {
        Key                       key = 0;
        bool                      valid = false;
        std::array<u8, Features>  values;
    };
    std::array<EvalFeatures, 256> evalCache{};
    Net                          net;
    std::string                  path;
    u64                          spent = 0;

    static bool load(std::istream& file, u64 trunkId, Net& loaded) {
        std::array<u8, 16> header{};
        file.read(reinterpret_cast<char*>(header.data()), header.size());
        if (!file || !std::equal(header.begin(), header.begin() + 8, "SFPOL7X"))
            return false;
        for (int i = 0; i < 8; ++i)
            loaded.trunkId |= u64(header[8 + i]) << (8 * i);
        if (trunkId != loaded.trunkId)
            return false;

        loaded.output.resize(Rows * Features);
        file.read(reinterpret_cast<char*>(loaded.output.data()), loaded.output.size());
        std::vector<u8> offsets(2 * Rows);
        file.read(reinterpret_cast<char*>(offsets.data()), offsets.size());
        if (!file || file.peek() != std::char_traits<char>::eof())
            return false;
        loaded.offsets.resize(Rows);
        for (int row = 0; row < Rows; ++row)
        {
            i8* native = loaded.output.data() + row * Features;
            std::array<i8, Features> canonical;
            std::copy_n(native, Features, canonical.begin());
            for (int i = 0; i < Features; ++i)
                native[activation_index(i)] = canonical[i];

            const int bias = offsets[2 * row] + 256 * offsets[2 * row + 1];
            loaded.offsets[row] = i16(bias < 32768 ? bias : bias - 65536);
        }
        return true;
    }

   public:
    bool begin_search(const std::string& filename, u64 trunkId) {
        spent = 0;
        if (filename == path)
            return !available() || net.trunkId == trunkId;

        Net loaded;
        if (!filename.empty() && filename != "<empty>")
        {
            const bool embedded = filename == "<embedded-v7>";
            PolicyBuffer buffer(embedded ? embedded_weights() : nullptr);
            std::ifstream disk;
            if (!embedded)
                disk.open(path_from_utf8(filename), std::ios::binary);
            std::istream file(embedded ? static_cast<std::streambuf*>(&buffer) : disk.rdbuf());
            if (!load(file, trunkId, loaded))
                return false;
        }
        net = std::move(loaded);
        path = filename;
        clear_cache();
        return true;
    }

    bool available() const { return !net.output.empty(); }

    bool can_order(Key key) const {
        const auto& slot = evalCache[key % evalCache.size()];
        const auto& rows = rowCache[key % rowCache.size()];
        return (slot.valid && slot.key == key) || (rows.count && rows.key == key);
    }

    u8* capture_eval(Key key) {
        auto& slot = evalCache[key % evalCache.size()];
        slot.key = key;
        slot.valid = true;
        return slot.values.data();
    }

    void clear_cache() {
        for (auto& slot : evalCache)
            slot.valid = false;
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

        const u64 cost = Features * count;
        if (spent + cost > 4096 * (1 + nodes / 256))
            return false;

        // Children may have replaced this slot since the value pass.
        const auto& slot = evalCache[key % evalCache.size()];
        if (!slot.valid || slot.key != key)
            return false;
        const u8* features = slot.values.data();
        const int base = Eval::NNUE::material_band(pos.count<ALL_PIECES>()) * MoveRows;
        float fresh[ShortlistSize];
        for (int j = 0; j < count; ++j)
        {
            const int row = base + oriented_row(pos, missing[j]);
            const int dot = Policy::dot<Features>(features, net.output.data() + row * Features);
            fresh[j] = dot / 4096.0f + net.offsets[row] / 1024.0f;
        }
        spent += cost;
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

};

}  // namespace Stockfish
