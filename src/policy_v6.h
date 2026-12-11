// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <array>

#include "movegen.h"
#include "nnue/material_stack.h"
#include "nnue/layers/affine_transform.h"
#include <vector>
#include "position.h"
#include "policy_v6_accumulator.h"
#include <fstream>
#include <string>
#include <sstream>
#include "policy_v11.h"
#include "policy_v6_dot.h"

namespace Stockfish {
class PolicyV6 {
   public:
    static int shared_bucket(const Position& pos, int shift) {
        return Eval::NNUE::material_band(pos.count<ALL_PIECES>(), shift);
    }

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
   public:
    // The value output has one row. Its weight index maps canonical feature
    // order to the native SIMD order of the final activation buffer.
    static constexpr int activation_index(int i) {
        return Eval::NNUE::Layers::AffineTransform<128, 1>::get_weight_index(i);
    }

    static int oriented_row(const Position& pos, Move m) {
        const Color us = pos.side_to_move();
        const int flip = (us == BLACK ? 56 : 0) ^ (file_of(pos.square<KING>(us)) >= FILE_E ? 7 : 0);
        return move_row(int(m.from_sq()) ^ flip, int(m.to_sq()) ^ flip, m);
    }
   private:
    struct Net {
        u64 trunkId = 0;
        bool shared = false;
        bool quiet = false;
        std::unique_ptr<Policy::V11::Head> bilinear;
        std::array<std::array<int, 1 << Policy::Quiet::FlagCount>, 8> flagBias{};
        int sharedBucketShift = Eval::NNUE::MaterialBandShift + 1;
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
    struct EvalFeatures {
        Key key;
        bool valid = false;
        std::array<u8, Policy::V11::InputDim> values;
    };
    // Allocated only for a shared-eval head, private to this search worker.
    std::vector<EvalFeatures> evalCache;
    std::vector<Policy::V11::Head::Context> contexts;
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
    static std::string embedded_v11();

    bool begin_search(const std::string& filename, u64 trunkId) {
        spent = 0;
        if (filename == path)
            return !net.shared || net.trunkId == trunkId;
        Net loaded;
        if (!filename.empty() && filename != "<empty>")
        {
            std::ifstream external;
            std::istringstream embedded;
            if (filename == "<embedded-v11>")
                embedded.str(embedded_v11());
            else
                external.open(path_from_utf8(filename), std::ios::binary);
            std::istream& file = filename == "<embedded-v11>" ? static_cast<std::istream&>(embedded)
                                                             : static_cast<std::istream&>(external);
            std::array<unsigned char, 16> header{};
            file.read(reinterpret_cast<char*>(header.data()), header.size());
            constexpr char magic[] = "SFPOLI6";
            constexpr char stackedMagic[] = "SFPOL6S";
            loaded.stacked = std::equal(header.begin(), header.begin() + 8, stackedMagic);
            const bool fine = std::equal(header.begin(), header.begin() + 8, "SFPOL7X");
            loaded.quiet = std::equal(header.begin(), header.begin() + 8, "SFPOL10");
            if (std::equal(header.begin(), header.begin() + 8, "SFP11D32"))
                loaded.bilinear = std::make_unique<Policy::V11::Head>();
            loaded.shared = loaded.bilinear || fine || loaded.quiet || std::equal(header.begin(), header.begin() + 8, "SFPOLI7");
            if (fine || loaded.quiet)
                loaded.sharedBucketShift = Eval::NNUE::MaterialBandShift;
            if (!file || (!loaded.shared && !loaded.stacked && !std::equal(header.begin(), header.begin() + 8, magic)))
                return false;
            auto scale = [&](int offset) {
                unsigned n = header[offset] + 256U * header[offset + 1];
                return header[offset + 2] == 0 && header[offset + 3] == 0 && n && n <= 1024
                       && (n & (n - 1)) == 0 ? int(n) : 0;
            };
            loaded.inputScale = scale(8);
            loaded.outputScale = scale(12);
            if (!loaded.shared && (!loaded.inputScale || !loaded.outputScale))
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
            if (loaded.shared)
            {
                for (int i = 0; i < 8; ++i)
                    loaded.trunkId |= u64(header[8 + i]) << (8 * i);
                if (trunkId != loaded.trunkId)
                    return false;
                if (loaded.bilinear)
                {
                    auto& head = *loaded.bilinear;
                    auto read = [&](auto& data) {
                        file.read(reinterpret_cast<char*>(data.data()), sizeof(data));
                    };
                    auto readShorts = [&](auto& data) {
                        std::vector<i16> values;
                        shorts(values, int(data.size()));
                        std::copy(values.begin(), values.end(), data.begin());
                    };
                    auto layer = [&](auto& fc) { read(fc.weights); readShorts(fc.bias); };
                    layer(head.first);
                    layer(head.second);
                    layer(head.projection);
                    readShorts(head.flags);
                    readShorts(head.promotions);
                }
                else
                {
                    const int rows = loaded.quiet ? 8 * Policy::Quiet::Rows
                                                  : (32 >> loaded.sharedBucketShift) * MoveRows;
                    bytes(loaded.output, rows * 128);
                    for (int row = 0; row < rows; ++row)
                    {
                        i8* native = loaded.output.data() + row * 128;
                        std::array<i8, 128> canonical;
                        std::copy_n(native, 128, canonical.begin());
                        for (int i = 0; i < 128; ++i)
                            native[activation_index(i)] = canonical[i];
                    }
                    shorts(loaded.phase, rows);
                    if (loaded.quiet)
                    {
                        std::vector<i16> flags;
                        shorts(flags, 8 * Policy::Quiet::FlagCount);
                        for (int b = 0; b < 8; ++b)
                            for (unsigned mask = 1; mask < loaded.flagBias[b].size(); ++mask)
                                for (int bit = 0; bit < Policy::Quiet::FlagCount; ++bit)
                                    if (mask & (1u << bit))
                                        loaded.flagBias[b][mask] += flags[b * Policy::Quiet::FlagCount + bit];
                    }
                }
            }
            else
            {
                bytes(loaded.weights, 12300 * half);
                shorts(loaded.bias, half);
                bytes(loaded.output, (loaded.stacked ? 4 : 1) * MoveRows * 256);
                shorts(loaded.phase, biasCount * MoveRows);
            }
            if (!file || file.peek() != std::char_traits<char>::eof())
                return false;
        }
        net = std::move(loaded);
        evalCache.resize(net.shared ? 256 : 0);
        contexts.resize(net.bilinear ? 16 : 0);
        path = filename;
        initialized = false;
        clear_cache();
        return true;
    }

    bool available() const { return net.bilinear || !net.output.empty(); }

    bool quiet_only() const { return net.bilinear || net.quiet; }

    bool v11() const { return bool(net.bilinear); }

    Policy::V11::Head::Context& context(Key key, const u8* features) {
        auto& c = contexts[key % contexts.size()];
        if (!c.valid || c.key != key)
            net.bilinear->prepare(c, key, features);
        return c;
    }

    int v11_score(const Position& pos, Move move, Policy::V11::Head::Context& c) const {
        return net.bilinear->score(c, Policy::V11::pair(pos, move), Policy::V11::flags(pos, move),
                                   Policy::V11::promotion(move));
    }

    bool shared_eval() const { return net.shared; }

    bool can_order(Key key) const {
        if (!net.shared)
            return available();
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
        for (auto& c : contexts)
            c.valid = false;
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

        u64 cost = net.shared ? 128 * count : 256 * (8 + count);
        u64 budget = 4096 * (1 + nodes / 256);
        if (net.bilinear)
        {
            const auto& c = contexts[key % contexts.size()];
            const bool hit = c.valid && c.key == key;
            cost = hit ? 0 : Policy::V11::InputDim * 512 + 512 * 256;
            std::array<bool, Policy::V11::Rows> requested{};
            for (int j = 0; j < count; ++j)
            {
                const int pair = Policy::V11::pair(pos, missing[j]);
                for (int row : {pair / 64 % 64, 64 + pair % 64, 128 + pair / 4096})
                {
                    if (!requested[row] && !(hit && c.ready[row]))
                        cost += 32 * 256;
                    requested[row] = true;
                }
            }
            budget = 1000000 + nodes * 1024;
        }
        if (spent + cost > budget)
            return false;

        float fresh[ShortlistSize];
        if (net.shared)
        {
            const auto& slot = evalCache[key % evalCache.size()];
            if (!slot.valid || slot.key != key)
                return false;
            const u8* features = slot.values.data();
            if (net.bilinear)
            {
                auto& gate = context(key, features);
                for (int j = 0; j < count; ++j)
                    fresh[j] = v11_score(pos, missing[j], gate) / 32768.0f;
            }
            else
            {
                const int bucket = shared_bucket(pos, net.sharedBucketShift);
                const int base = bucket * (net.quiet ? Policy::Quiet::Rows : MoveRows);
                for (int j = 0; j < count; ++j)
                {
                    const int row = base + (net.quiet ? Policy::Quiet::row(pos, missing[j])
                                                      : oriented_row(pos, missing[j]));
                    const int flags = net.quiet ? net.flagBias[bucket][Policy::Quiet::flags(pos, missing[j])]
                                                : 0;
                    const int dot = Policy::dot<128>(features, net.output.data() + row * 128);
                    fresh[j] = dot / 4096.0f + (net.phase[row] + flags) / 1024.0f;
                }
            }
        }
        else
            score_uncached(pos, missing, count, fresh);
        spent += cost;
        for (int j = 0; j < count; ++j)
            logits[indices[j]] = fresh[j];

        entry.key = key;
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
                sum = Policy::dot(hidden, weights);
            else
                for (int j = 0; j < 256; ++j)
                    sum += hidden[j] * weights[j];
            logits[i] = sum / divisor + offsets[row] / 1024.0f;
        }
    }
};
}
