/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "policy_v7.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <fstream>
#include <streambuf>
#include <utility>

#include "attacks.h"
#include "bitboard.h"
#include "misc.h"
#include "movegen.h"
#include "nnue/layers/affine_transform.h"
#include "nnue/nnue_common.h"
#include "nnue/simd.h"
#include "position.h"

// Fishtest supplies the evaluation NNUE separately. Embed the policy in the candidate.
#if !defined(_MSC_VER) && !defined(__wasm__)
    // Universal builds compile each slice with a different Stockfish namespace.
    #define INCBIN_PREFIX Stockfish
    #define INCBIN_SILENCE_BITCODE_WARNING
    #include "incbin/incbin.h"
INCBIN(EmbeddedPolicy, "policy-v7-embedded.policy");
#endif

namespace Stockfish {

namespace {

class PolicyBuffer: public std::streambuf {
   public:
    PolicyBuffer() {
#if !defined(_MSC_VER) && !defined(__wasm__)
        auto* bytes = INCBIN_CONCATENATE(Stockfish, EmbeddedPolicyData);
        auto* data  = const_cast<char*>(reinterpret_cast<const char*>(bytes));
        setg(data, data, data + INCBIN_CONCATENATE(Stockfish, EmbeddedPolicySize));
#endif
    }
};

// The export has 1858 rows per bucket. Normal moves occupy the first 1792
// in from/to square order. The shortlist never includes promotions or castling.
constexpr int  MoveRows   = 1858;
constexpr auto NormalRows = [] {
    std::array<std::array<u16, SQUARE_NB>, SQUARE_NB> rows{};
    u16                                               row = 0;
    for (Square from = SQ_A1; from <= SQ_H8; ++from)
    {
        Bitboard targets = Attacks::attacks_bb(QUEEN, from) | Attacks::attacks_bb(KNIGHT, from);
        for (Square to = SQ_A1; to <= SQ_H8; ++to)
            if (targets & to)
                rows[from][to] = row++;
    }
    return rows;
}();
static_assert(NormalRows[SQ_H8][SQ_G8] == 1791);

int oriented_row(const Position& pos, Move m) {
    assert(m.type_of() == NORMAL);
    const Color us     = pos.side_to_move();
    const int   mirror = file_of(pos.square<KING>(us)) >= FILE_E ? 7 : 0;
    return NormalRows[int(relative_square(us, m.from_sq())) ^ mirror]
                     [int(relative_square(us, m.to_sq())) ^ mirror];
}

template<typename Vector>
inline Vector load_bytes(const void* address) {
    Vector value;
    std::memcpy(&value, address, sizeof(value));
    return value;
}

// V7 activations in this kernel are 0..127. Two signed byte products fit
// in i16 even for -128 weights, so NNUE's pairwise maddubs is exact.
// Cached features and weight rows can be unaligned.
template<int Width>
inline int dot_product(const u8* hidden, const i8* row) {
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

}  // namespace

bool PolicyV7::load(std::istream& file, u64 trunkId, Net& loaded) {
    // The export stores the trunk fingerprint, then all weight rows, then their biases.
    char magic[8];
    if (!file.read(magic, sizeof(magic)) || std::memcmp(magic, "SFPOL7X", sizeof(magic)))
        return false;
    Eval::NNUE::read_little_endian(file, &loaded.trunkId, 1);
    if (!file || loaded.trunkId != trunkId)
        return false;

    constexpr int Rows = 8 * MoveRows;
    loaded.output.resize(Rows * Features);
    loaded.offsets.resize(Rows);
    file.read(reinterpret_cast<char*>(loaded.output.data()), loaded.output.size());
    Eval::NNUE::read_little_endian(file, loaded.offsets.data(), Rows);
    if (!file || file.peek() != std::char_traits<char>::eof())
        return false;

    // Match the native SIMD order of the final NNUE activation buffer.
    using ValueOutput = Eval::NNUE::Layers::AffineTransform<Features, 1>;
    for (int row = 0; row < Rows; ++row)
    {
        i8*                      native = loaded.output.data() + row * Features;
        std::array<i8, Features> canonical;
        std::copy_n(native, Features, canonical.begin());
        for (int i = 0; i < Features; ++i)
            native[ValueOutput::get_weight_index(i)] = canonical[i];
    }
    return true;
}

bool PolicyV7::begin_search(const std::string& filename, u64 trunkId) {
    spent = 0;
    if (filename == path)
        return !available() || net.trunkId == trunkId;

    Net loaded;
    if (filename == "<embedded-v7>")
    {
        PolicyBuffer buffer;
        std::istream file(&buffer);
        if (!load(file, trunkId, loaded))
            return false;
    }
    else if (!filename.empty() && filename != "<empty>")
    {
        std::ifstream file(path_from_utf8(filename), std::ios::binary);
        if (!load(file, trunkId, loaded))
            return false;
    }
    net  = std::move(loaded);
    path = filename;
    clear_cache();
    return true;
}


void PolicyV7::clear_cache() {
    for (auto& slot : evalCache)
        slot.valid = false;
    for (auto& entry : rowCache)
        entry.count = 0;
}

// Cache raw logits by position and move. A different shortlist at the same
// position only pays for the missing rows.
bool PolicyV7::score(const Position& pos, const ExtMove* moves, int n, float* logits, u64 nodes) {
    assert(n >= 2 && n <= ShortlistSize);
    const Key  key   = pos.key();
    auto&      entry = rowCache[key % rowCache.size()];
    int        indices[ShortlistSize], count = 0;
    const auto end = entry.moves.begin() + (entry.key == key ? entry.count : 0);
    for (int i = 0; i < n; ++i)
    {
        const auto it = std::find(entry.moves.begin(), end, static_cast<Move>(moves[i]));
        if (it != end)
            logits[i] = entry.logits[it - entry.moves.begin()];
        else
            indices[count++] = i;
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
    // Eight material bands: 1-4 pieces, 5-8, ..., 29-32.
    const int base = (pos.count<ALL_PIECES>() - 1) / 4 * MoveRows;
    for (int j = 0; j < count; ++j)
    {
        const int row      = base + oriented_row(pos, moves[indices[j]]);
        const int dot      = dot_product<Features>(features, net.output.data() + row * Features);
        logits[indices[j]] = dot / 4096.0f + net.offsets[row] / 1024.0f;
    }
    spent += cost;

    entry.key   = key;
    entry.count = n;
    for (int i = 0; i < n; ++i)
    {
        entry.moves[i]  = moves[i];
        entry.logits[i] = logits[i];
    }
    return true;
}

}  // namespace Stockfish
