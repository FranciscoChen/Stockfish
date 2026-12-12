// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <cstring>

#include "movegen.h"
#include "position.h"
#include "nnue/nnue_architecture.h"

#include "nnue/simd.h"

namespace Stockfish::Policy {

template<typename Vector>
inline Vector load_bytes(const void* address) {
    Vector value;
    std::memcpy(&value, address, sizeof(value));
    return value;
}

// Clipped activations in this kernel are 0..127. Two signed byte products fit
// in i16 even for -128 weights, so NNUE's pairwise maddubs is exact.
// The embedded output rows follow a file header and can be unaligned.
template<int Width = 256>
inline int dot(const u8* hidden, const i8* row) {
    namespace simd = Eval::NNUE::SIMD;
#if defined(USE_AVX512)
    auto sum = _mm512_setzero_si512();
    for (int j = 0; j < Width; j += 64)
        simd::m512_add_dpbusd_epi32(sum, load_bytes<__m512i>(hidden + j),
                                    load_bytes<__m512i>(row + j));
    return simd::m512_hadd(sum, 0);
#elif defined(USE_AVX2)
    auto sum = _mm256_setzero_si256();
    for (int j = 0; j < Width; j += 32)
        simd::m256_add_dpbusd_epi32(sum, load_bytes<__m256i>(hidden + j),
                                    load_bytes<__m256i>(row + j));
    return simd::m256_hadd(sum, 0);
#elif defined(USE_SSSE3)
    auto sum = _mm_setzero_si128();
    for (int j = 0; j < Width; j += 16)
        simd::m128_add_dpbusd_epi32(sum, load_bytes<__m128i>(hidden + j),
                                    load_bytes<__m128i>(row + j));
    return simd::m128_hadd(sum, 0);
#elif USE_NEON >= 8 || defined(USE_NEON_DOTPROD)
    auto sum = vdupq_n_s32(0);
    for (int j = 0; j < Width; j += 16)
    {
        auto h = vreinterpretq_s8_u8(vld1q_u8(hidden + j));
        auto w = vld1q_s8(row + j);
    #if defined(USE_NEON_DOTPROD)
        simd::dotprod_m128_add_dpbusd_epi32(sum, h, w);
    #else
        simd::neon_m128_add_dpbusd_epi32(sum, h, w);
    #endif
    }
    return simd::neon_m128_hadd(sum, 0);
#else
    int sum = 0;
    for (int j = 0; j < Width; ++j)
        sum += hidden[j] * row[j];
    return sum;
#endif
}

}  // namespace Stockfish::Policy

namespace Stockfish::Policy::V11 {

inline bool candidate(const Position& pos, Move move) {
    return move.type_of() != PROMOTION && !pos.capture(move);
}

constexpr int InputDim = Eval::NNUE::L1;
constexpr int Rows = 64 + 64 + 6;

template<int Input, int Output>
struct Affine {
    std::array<std::array<i8, Input>, Output> weights;
    std::array<i16, Output> bias;
    int operator()(const u8* x, int row) const {
        return (Policy::dot<Input>(x, weights[row].data()) + bias[row] + 32) >> 6;
    }
};

struct Head {
    Affine<InputDim, 512> first;
    Affine<512, 256> second;
    Affine<256, Rows * 32> projection;
    std::array<i16, 11> flags;
    std::array<i16, 4> promotions;

    struct Context {
        Key key{};
        bool valid{};
        std::array<u8, 256> hidden;
        std::array<bool, Rows> ready;
        std::array<std::array<i16, 32>, Rows> projected;
    };

    void prepare(Context& c, Key key, const u8* x) const {
        std::array<u8, 512> h;
        for (int i = 0; i < 512; ++i)
            h[i] = u8(std::clamp(first(x, i), 0, 127));
        for (int i = 0; i < 256; ++i)
            c.hidden[i] = u8(std::clamp(second(h.data(), i), 0, 127));
        c.ready.fill(false);
        c.key = key;
        c.valid = true;
    }

    const i16* project(Context& c, int row) const {
        if (!c.ready[row])
        {
            for (int j = 0; j < 32; ++j)
                c.projected[row][j] = i16(std::clamp(projection(c.hidden.data(), row * 32 + j), -64, 63));
            c.ready[row] = true;
        }
        return c.projected[row].data();
    }

    int score(Context& c, int pair, unsigned mask, int promotion) const {
        auto from = project(c, pair / 64 % 64);
        auto to = project(c, 64 + pair % 64);
        auto piece = project(c, 128 + pair / 4096);
#ifdef USE_AVX2
        auto sum32 = _mm256_setzero_si256();
        for (int j = 0; j < 32; j += 16)
        {
            auto product = _mm256_mullo_epi16(load_bytes<__m256i>(from + j), load_bytes<__m256i>(piece + j));
            sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(product, load_bytes<__m256i>(to + j)));
        }
        int sum = Eval::NNUE::SIMD::m256_hadd(sum32, 0);
#else
        int sum = 0;
        for (int j = 0; j < 32; ++j)
            sum += from[j] * piece[j] * to[j];
#endif
        for (unsigned j = 0; j < flags.size(); ++j)
            if (mask & (1u << j))
                sum += 32 * flags[j];
        return sum + (promotion ? 32 * promotions[promotion - 1] : 0);
    }
};

inline int pair(const Position& pos, Move m) {
    Color us = pos.side_to_move();
    int flip = (us == BLACK ? 56 : 0) ^ (file_of(pos.square<KING>(us)) >= FILE_E ? 7 : 0);
    return 4096 * (type_of(pos.moved_piece(m)) - PAWN) + 64 * (int(m.from_sq()) ^ flip) + (int(m.to_sq()) ^ flip);
}
inline unsigned flags(const Position& pos, Move m) {
    const Color us = pos.side_to_move();
    const PieceType pt = type_of(pos.moved_piece(m));
    const Square from = m.from_sq(), to = m.type_of() == CASTLING
        ? relative_square(us, m.to_sq() > from ? SQ_G1 : SQ_C1) : m.to_sq();
    const Bitboard threats = pos.threats_by(ALL_PIECES);
    Bitboard targets = 0;
    if (m.type_of() == NORMAL)
    {
        const Bitboard occupied = (pos.pieces() ^ from) | to;
        const Bitboard attacks = pt == PAWN ? Attacks::attacks_bb(PAWN, to, us)
                                            : Attacks::attacks_bb(pt, to, occupied);
        targets = attacks & pos.pieces(~us) & ~pos.pieces(KING);
    }
    Bitboard lesser = 0;
    for (int p = PAWN; p < pt; ++p)
        if (pt == KING || PieceValue[p] < PieceValue[pt])
            lesser |= pos.threats_by(PieceType(p));
    const Bitboard file = file_bb(to);
    const Bitboard files = file | shift(file, EAST) | shift(file, WEST);
    const Bitboard ahead = us == WHITE ? (~Rank1BB << (8 * rank_of(to)))
                                       : (~Rank8BB >> (8 * (7 - rank_of(to))));
    return unsigned(bool(pos.threats_by(PAWN) & to)) | (unsigned(bool(lesser & to)) << 1)
         | (unsigned(bool(pos.attackers_to(to, pos.pieces() ^ from) & (pos.pieces(us) ^ from))) << 2)
         | (unsigned(bool(threats & from)) << 3)
         | (unsigned(bool(pos.blockers_for_king(us) & from)) << 4)
         | (unsigned(pos.gives_check(m)) << 5)
         | (unsigned(bool(pos.blockers_for_king(~us) & from)) << 6)
         | (unsigned(bool(targets & ~threats)) << 7)
         | (unsigned(pt == PAWN && !pos.capture(m) && !(ahead & files & pos.pieces(~us, PAWN))) << 8)
         | (unsigned(bool(Attacks::attacks_bb(KING, pos.square<KING>(~us), pos.pieces()) & to)) << 9)
         | (unsigned(m.type_of() == PROMOTION) << 10);
}
inline int promotion(Move m) {
    return m.type_of() == PROMOTION ? int(m.promotion_type()) - int(KNIGHT) + 1 : 0;
}

}  // namespace Stockfish::Policy::V11

namespace Stockfish {

// Each worker caches evaluation features, projected rows and shortlist scores.
// All workers share the same immutable embedded weights.
class PolicyV11 {
   public:
    static constexpr int ShortlistSize = 8;

   private:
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
    std::array<EvalFeatures, 256> evalCache{};
    std::array<Policy::V11::Head::Context, 16> contexts{};
    const Policy::V11::Head* head = nullptr;
    u64 spent = 0;

   public:
    bool begin_search(u64 trunkId);

    Policy::V11::Head::Context& context(Key key, const u8* features) {
        auto& c = contexts[key % contexts.size()];
        if (!c.valid || c.key != key)
            head->prepare(c, key, features);
        return c;
    }

    int v11_score(const Position& pos, Move move, Policy::V11::Head::Context& c) const {
        return head->score(c, Policy::V11::pair(pos, move), Policy::V11::flags(pos, move),
                                   Policy::V11::promotion(move));
    }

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
        for (auto& c : contexts)
            c.valid = false;
        for (auto& slot : evalCache)
            slot.valid = false;
        for (auto& entry : rowCache)
            entry.count = 0;
    }

    // Reuse raw logits, never the search-dependent ordering.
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

        const auto& c = contexts[key % contexts.size()];
        const bool hit = c.valid && c.key == key;
        u64 cost = hit ? 0 : Policy::V11::InputDim * 512 + 512 * 256;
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
        if (spent + cost > 1000000 + nodes * 1024)
            return false;

        const auto& slot = evalCache[key % evalCache.size()];
        if (!slot.valid || slot.key != key)
            return false;
        auto& ctx = context(key, slot.values.data());
        for (int j = 0; j < count; ++j)
            logits[indices[j]] = v11_score(pos, missing[j], ctx) / 32768.0f;
        spent += cost;

        entry.key = key;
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
