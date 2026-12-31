// SPDX-License-Identifier: GPL-3.0-or-later
// Astra Pivot, the value (ASTRA-PIVOT.md). Links' tables, armies and layers, plus: every piece combines what threatens it, what it
// reaches and what it protects before it is added to the board (stream P), and the eight streams of evidence are also read separately.
#pragma once
#include "board.h"  // links/candidate

namespace pivot {
using namespace trial;

// Squares at distance exactly two.
inline constexpr auto Ring2 = [] {
    std::array<Bitboard, 64> z{};
    for (int a = 0; a < 64; ++a)
        for (int b = 0; b < 64; ++b) {
            const int f = a % 8 > b % 8 ? a % 8 - b % 8 : b % 8 - a % 8, r = a / 8 > b / 8 ? a / 8 - b / 8 : b / 8 - a / 8;
            if ((f > r ? f : r) == 2) z[a] |= Bitboard(1) << b;
        }
    return z;
}();

constexpr int Streams = 8, Mixes = 4, Bands = 8, QueenStates = 4, PawnLayouts = 3, Parts = Bands + QueenStates + PawnLayouts;
struct Mix {
    i8  weight[Mixes][Width][Streams];
    i32 bias[Mixes][Width];
    i8  inject[Mixes][Width], linear[Mixes][Width], square[Mixes][Width];
};
static_assert(sizeof(Mix) == 1920);

// The column at place i of the interleaved order the 128-bit lanes give.
constexpr int column(int i) { return i % 8 < 4 ? i / 8 * 4 + i % 4 : 16 + i / 8 * 4 + i % 4; }

struct ValueWeights : trial::ValueWeights {
    Row role[12 * 16];
    u8  shift[Bands][Streams];
    Mix part[Parts];  // men, queens, pawns: added up into the 96 below
    // What training's normalization leaves behind: a factor for the control sums (4096: as before), shifts for facts, control and links, and
    // shifts for the four sums of products. Every network from before has the plain ones.
    alignas(32) i16 scale[Width], add[3][Width];
    alignas(32) i32 lift[Bands][4][Width];
    ValueWeights() { plain(); }
    void plain() { std::fill_n(scale, Width, i16(4096)), std::memset(add, 0, sizeof add), std::memset(lift, 0, sizeof lift); }
    struct alignas(32) Ready {
        i8  weight[Mixes][2][Width][4];
        i32 bias[Mixes][Width];
        i8  inject[Width][4], linear[Mixes * Width], square[Mixes * Width];
    } ready[Bands * QueenStates * PawnLayouts];

    void expand() {
        const auto sum = [](int a, int b, int c, int most) { return std::clamp(a + b + c, -most - (most == 127), most); };
        for (int m = 0; m < Bands; ++m) for (int q = 0; q < QueenStates; ++q) for (int l = 0; l < PawnLayouts; ++l) {
            const Mix &a = part[m], &b = part[Bands + q], &c = part[Bands + QueenStates + l];
            auto& r = ready[(m * QueenStates + q) * PawnLayouts + l];
            for (int j = 0; j < Mixes; ++j) for (int i = 0; i < Width; ++i) {
                const int k = column(i);
                for (int g = 0; g < Streams; ++g) r.weight[j][g / 4][i][g % 4] = i8(sum(a.weight[j][k][g], b.weight[j][k][g], c.weight[j][k][g], 127));
                r.bias[j][i] = sum(a.bias[j][k], b.bias[j][k], c.bias[j][k], 1000000);
                r.inject[i][j] = i8(sum(a.inject[j][k], b.inject[j][k], c.inject[j][k], 127));
                r.linear[j * Width + i] = i8(sum(a.linear[j][i], b.linear[j][i], c.linear[j][i], 127));
                r.square[j * Width + i] = i8(sum(a.square[j][i], b.square[j][i], c.square[j][i], 127));
            }
        }
    }
    // Dense random numbers, no zeros, every new neuron in its active range: for timing and checks.
    void init(Seed& rng) {
        trial::ValueWeights::init(rng);
        rng.rows(role, -31, 31);
        for (auto& s : shift) { const u8 z[] = {0, 0, 0, 0, 1, 1, 1, 9}; std::copy_n(z, 8, s); }
        for (int n = 0; n < Parts; ++n) {
            Mix& m = part[n];
            const int size = n < Bands ? 20 : 8;
            rng.fill(m.weight, -size, size);
            for (int j = 0; j < Mixes; ++j) for (int k = 0; k < Width; ++k) {
                int s = 0;
                for (int g = 0; g < Streams; ++g) s += m.weight[j][k][g];
                m.bias[j][k] = (n < Bands ? 64 * 40 : 0) - 64 * s;
            }
            rng.fill(m.inject, -size, size); rng.fill(m.linear, -size, size); rng.fill(m.square, -size, size);
        }
        expand();
    }

    static int set(const Position& p) {
        const Color us = p.side_to_move();
        const auto pawns = p.pieces(PAWN);
        constexpr Bitboard Left = 0x0f0f0f0f0f0f0f0fULL;
        const int layout = !pawns ? 2 : !(pawns & Left) || !(pawns & ~Left) ? 1 : 0;
        return ((popcount(p.pieces()) - 1) / 4 * QueenStates + bool(p.pieces(us, QUEEN)) + 2 * bool(p.pieces(~us, QUEEN))) * PawnLayouts + layout;
    }

    // Links' local term, kept apart, with each occupied square's control and lines for its piece.
    void local(const Position& p, const State& s, const Context& ctx, Bitboard targets, Sum& c, uint16_t* sites, Row* inner) const {
        const int us = p.side_to_move();
        while (targets) {
            const Square q = pop_lsb(targets);
            const Piece pc = p.piece_on(q);
            int k;
            if (pc == NO_PIECE) k = 16 + ctx.route[q];
            else {
                const int side = color_of(pc) ^ us;
                k = side * 6 + type_of(pc) - 1;
                if (type_of(pc) == PAWN && (s.pawns.open[color_of(pc)] & q)) k = 12 + side * 2 + bool(s.pawns.passed[color_of(pc)] & q);
            }
            const int index = k * 64 + (int(q) ^ (us * 56));
            sites[q] = uint16_t(index);
            const auto &u = site[index], &v = control[ctx.direct[0][q] + 64 * ctx.direct[1][q]], &w = line[ctx.through[q]];
            auto& in = inner[q];
            for (int i = 0; i < Width; ++i) in.w[i] = i8(v.w[i] + w.w[i]);
            for (int i = 0; i < Width; ++i) c.x[i] += u.w[i] * in.w[i];
        }
        for (int i = 0; i < Width; ++i) c.x[i] = i16((c.x[i] * scale[i] >> 16) + add[1][i]);
    }

    void pieces(const Position& p, const State& s, const Context& ctx, Sum& f, Sum& l, i32* pool, const uint16_t* sites, const Row* inner) const {
        const auto occupied = p.pieces();
        const auto us = p.side_to_move();
        const int flip = 56 * us;
#if TRIAL_SIMD
        const auto zero = _mm256_setzero_si256(), top = _mm256_set1_epi16(127);
        const auto wide = [](const i8* w) { return _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(w))); };
        __m256i links[2]{zero, zero}, sum[4]{zero, zero, zero, zero};
#endif
        for (int side : {0, 1}) {
            const Color c = Color(us ^ side);
            const auto good = ~(p.pieces(c) | ctx.all[1 - side]);
            const int king = int(p.square<KING>(~c));
            const auto one = attacks_bb(KING, Square(king)), two = Ring2[king], home = attacks_bb(KING, p.square<KING>(c)), pinned = p.blockers_for_king(c);
            for (int t = PAWN; t <= KING; ++t)
                for (auto b = s.pieces[c][t]; b;) {
                    const Square q = pop_lsb(b);
                    const int from = int(q) ^ flip, kind = 6 * side + t - 1;
                    const Bitboard attacks = ctx.moves[q];
                    if (t != PAWN) f.add(room[(side * 75 + roomStart[t] + popcount(attacks & good)) * 64 + from]);
                    const auto& src = source[64 * (12 * bool(ctx.all[1 - side] & q) + kind) + from];
                    const auto &own = site[sites[q]], &in = inner[q];
                    const auto& job = role[16 * kind + bool(attacks & one) + 2 * bool(attacks & two) + 4 * bool(attacks & home) + 8 * bool(pinned & q)];
                    auto targets = attacks & occupied;
#if TRIAL_SIMD
                    __m256i d[2]{zero, zero};
                    while (targets) {
                        const auto& r = site[sites[pop_lsb(targets)]];
                        d[0] = _mm256_add_epi16(d[0], wide(r.w)), d[1] = _mm256_add_epi16(d[1], wide(r.w + 16));
                    }
                    for (int h : {0, 1}) {
                        links[h] = _mm256_add_epi16(links[h], _mm256_mullo_epi16(d[h], wide(src.w + 16 * h)));
                        auto z = _mm256_add_epi16(_mm256_add_epi16(d[h], wide(own.w + 16 * h)), _mm256_add_epi16(_mm256_slli_epi16(wide(in.w + 16 * h), 1), wide(job.w + 16 * h)));
                        z = _mm256_min_epi16(_mm256_max_epi16(z, zero), top);
                        z = _mm256_mullo_epi16(z, z);
                        sum[2 * h] = _mm256_add_epi32(sum[2 * h], _mm256_unpacklo_epi16(z, zero));
                        sum[2 * h + 1] = _mm256_add_epi32(sum[2 * h + 1], _mm256_unpackhi_epi16(z, zero));
                    }
#else
                    int d[Width]{};
                    while (targets) {
                        const auto& r = site[sites[pop_lsb(targets)]];
                        for (int i = 0; i < Width; ++i) d[i] += r.w[i];
                    }
                    for (int i = 0; i < Width; ++i) {
                        l.x[i] = i16(l.x[i] + d[i] * src.w[i]);
                        const int z = std::clamp(d[i] + own.w[i] + 2 * in.w[i] + job.w[i], 0, 127);
                        pool[i] += z * z;
                    }
#endif
                }
            for (auto b = s.pawns.passed[c]; b;) {
                const int q = int(pop_lsb(b)) ^ (56 * c), k = king ^ (56 * c);
                f.add(runner[(side * 48 + q - 8) * 8 + std::max(std::abs(k % 8 - q % 8), 7 - k / 8)]);
            }
        }
#if TRIAL_SIMD
        for (int h : {0, 1}) write32(l.x + 16 * h, _mm256_srai_epi16(links[h], 4));
        for (int h = 0; h < 4; ++h) write32(pool + 8 * h, sum[h]);  // 0-3 8-11, 4-7 12-15, ... : pack() undoes it
#else
        for (auto& x : l.x) x >>= 4;
#endif
        constexpr Bitboard dark = 0xaa55aa55aa55aa55ULL;
        const auto counts = [&](int i, PieceType t, Bitboard area) {
            f.add(force[i * 121 + std::min(10, popcount(s.pieces[us][t] & area)) * 11 + std::min(10, popcount(s.pieces[~us][t] & area))]);
        };
        counts(0, PAWN, ~0ULL); counts(1, KNIGHT, ~0ULL);
        counts(2, BISHOP, us ? ~dark : dark); counts(3, BISHOP, us ? dark : ~dark);
        counts(4, ROOK, ~0ULL); counts(5, QUEEN, ~0ULL);
        f.add(clock[std::min(p.rule50_count(), 99)]);
        if (p.ep_square() != SQ_NONE) f.add(ep[file_of(p.ep_square())]);
        if (p.can_castle(ANY_CASTLING)) for (int i = 0; i < 4; ++i) {
            const auto cr = CastlingRights(1 << (i ^ (2 * us)));
            if (p.can_castle(cr)) f.add(rights[8 * i + file_of(p.castling_rook_square(cr))]);
        }
    }

    int evaluate(const State& s, const Position& p, Context& ctx) const {
        Sum f = s.pawns.links[p.side_to_move()], c{}, l{};
        alignas(32) i32 pool[Width]{};
        uint16_t sites[64];
        Row inner[64];
        const auto targets = map(p, s, ctx, f);
        local(p, s, ctx, targets, c, sites, inner);
        pieces(p, s, ctx, f, l, pool, sites, inner);
        for (int i = 0; i < Width; ++i) f.x[i] = i16(f.x[i] + add[0][i]), l.x[i] = i16(l.x[i] + add[2][i]);
        cross(s, p.side_to_move(), ctx.products);
        const int id = set(p), band = id / (QueenStates * PawnLayouts);
        const auto& layers = stage[band];
        const auto& mix = ready[id];
        const u8* down = shift[band];
        alignas(32) u8 r[Mixes * Width], q[Mixes * Width];
#if TRIAL_SIMD
        const auto ones = _mm256_set1_epi16(1), zero = _mm256_setzero_si256(), low = _mm256_set1_epi8(-64), high = _mm256_set1_epi8(63), middle = _mm256_set1_epi8(64);
        const auto byte = [&](__m256i x) { return _mm256_add_epi8(_mm256_min_epi8(_mm256_max_epi8(x, low), high), middle); };
        const auto product = [&](__m256i u, const void* w) { return _mm256_madd_epi16(_mm256_maddubs_epi16(u, read32(w)), ones); };
        __m256i x[Streams], total[4];
        for (int k = 0; k < 4; ++k) total[k] = read32(layers.first.bias + 8 * k);
        for (int z = 0; z < 4; ++z) {
            __m256i a[4];
            for (int k = 0; k < 4; ++k) a[k] = read32(lift[band][z] + 8 * k);
            for (int i = z * N / 4; i < (z + 1) * N / 4; ++i) {
                i32 four;
                std::memcpy(&four, ctx.products + 4 * i, 4);
                const auto v = _mm256_set1_epi32(four);
                for (int k = 0; k < 4; ++k) a[k] = _mm256_add_epi32(a[k], product(v, layers.first.weight[i] + 8 * k));
            }
            const auto n = _mm_cvtsi32_si128(6 + down[z]);
            for (int k = 0; k < 4; ++k) total[k] = _mm256_add_epi32(total[k], a[k]), a[k] = _mm256_sra_epi32(a[k], n);
            x[z] = byte(_mm256_permutevar8x32_epi32(_mm256_packs_epi16(_mm256_packs_epi32(a[0], a[1]), _mm256_packs_epi32(a[2], a[3])), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
        }
        const Sum* const three[] = {&f, &c, &l};
        for (int z = 0; z < 3; ++z) {
            const auto n = _mm_cvtsi32_si128(down[4 + z]);
            x[4 + z] = byte(_mm256_permute4x64_epi64(_mm256_packs_epi16(_mm256_sra_epi16(read32(three[z]->x), n), _mm256_sra_epi16(read32(three[z]->x + 16), n)), 0xd8));
        }
        {
            const auto n = _mm_cvtsi32_si128(down[7]);
            __m256i a[4];
            for (int k = 0; k < 4; ++k) a[k] = _mm256_sra_epi32(read32(pool + 8 * k), n);
            x[7] = byte(_mm256_permute4x64_epi64(_mm256_packs_epi16(_mm256_packs_epi32(a[0], a[1]), _mm256_packs_epi32(a[2], a[3])), 0xd8));
        }
        __m256i half[2];
        for (int h : {0, 1}) {
            auto a = _mm256_permute4x64_epi64(_mm256_packs_epi32(_mm256_srai_epi32(total[2 * h], 6), _mm256_srai_epi32(total[2 * h + 1], 6)), 0xd8);
            a = _mm256_adds_epi16(a, _mm256_add_epi16(_mm256_add_epi16(read32(f.x + 16 * h), read32(c.x + 16 * h)), read32(l.x + 16 * h)));
            a = _mm256_min_epi16(_mm256_max_epi16(a, zero), _mm256_set1_epi16(127));
            half[h] = _mm256_srli_epi16(_mm256_mullo_epi16(a, a), 7);
        }
        write32(ctx.h, _mm256_permute4x64_epi64(_mm256_packus_epi16(half[0], half[1]), 0xd8));

        // Four byte streams side by side, a column to each 32-bit place, in the order of column().
        const auto weave = [](const __m256i* v, __m256i* y) {
            const auto a = _mm256_unpacklo_epi8(v[0], v[1]), b = _mm256_unpackhi_epi8(v[0], v[1]), c = _mm256_unpacklo_epi8(v[2], v[3]), d = _mm256_unpackhi_epi8(v[2], v[3]);
            y[0] = _mm256_unpacklo_epi16(a, c), y[1] = _mm256_unpackhi_epi16(a, c), y[2] = _mm256_unpacklo_epi16(b, d), y[3] = _mm256_unpackhi_epi16(b, d);
        };
        __m256i y[8], out[Mixes], e[4], more[4];
        weave(x, y), weave(x + 4, y + 4);
        for (int j = 0; j < Mixes; ++j) {
            __m256i u[4];
            for (int k = 0; k < 4; ++k)
                u[k] = _mm256_srai_epi32(_mm256_add_epi32(read32(mix.bias[j] + 8 * k), _mm256_add_epi32(product(y[k], mix.weight[j][0][8 * k]), product(y[4 + k], mix.weight[j][1][8 * k]))), 6);
            out[j] = _mm256_max_epi8(_mm256_packs_epi16(_mm256_packs_epi32(u[0], u[1]), _mm256_packs_epi32(u[2], u[3])), zero);
            const auto a = _mm256_unpacklo_epi8(out[j], zero), b = _mm256_unpackhi_epi8(out[j], zero);
            write32(r + j * Width, out[j]);
            write32(q + j * Width, _mm256_packus_epi16(_mm256_srli_epi16(_mm256_mullo_epi16(a, a), 7), _mm256_srli_epi16(_mm256_mullo_epi16(b, b), 7)));
        }
        weave(out, y);
        for (int k = 0; k < 4; ++k) e[k] = product(y[k], mix.inject[8 * k]);
        more[0] = _mm256_permute2x128_si256(e[0], e[1], 0x20), more[1] = _mm256_permute2x128_si256(e[2], e[3], 0x20);
        more[2] = _mm256_permute2x128_si256(e[0], e[1], 0x31), more[3] = _mm256_permute2x128_si256(e[2], e[3], 0x31);
        const auto& deep = layers.deep[0];
        for (int k = 0; k < 4; ++k) more[k] = _mm256_add_epi32(more[k], read32(deep.bias + 8 * k));
        for (int i = 0; i < Width / 4; ++i) {
            i32 four;
            std::memcpy(&four, ctx.h + 4 * i, 4);
            const auto v = _mm256_set1_epi32(four);
            for (int k = 0; k < 4; ++k) more[k] = _mm256_add_epi32(more[k], product(v, deep.weight[i] + 8 * k));
        }
        for (auto& m : more) m = _mm256_srai_epi32(m, 6);
        write32(ctx.h + Width, _mm256_permutevar8x32_epi32(_mm256_max_epi8(_mm256_packs_epi16(_mm256_packs_epi32(more[0], more[1]), _mm256_packs_epi32(more[2], more[3])), zero), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
#else
        u8 x[Streams][Width];
        const auto byte = [](int v) { return u8(std::clamp(v, -64, 63) + 64); };
        for (int k = 0; k < Width; ++k) {
            int all = layers.first.bias[k];
            for (int z = 0; z < 4; ++z) {
                int a = lift[band][z][k];
                for (int i = z * N; i < (z + 1) * N; ++i) a += ctx.products[i] * layers.first.weight[i / 4][k][i % 4];
                all += a, x[z][k] = byte(a >> (6 + down[z]));
            }
            x[4][k] = byte(f.x[k] >> down[4]), x[5][k] = byte(c.x[k] >> down[5]), x[6][k] = byte(l.x[k] >> down[6]), x[7][k] = byte(pool[k] >> down[7]);
            const int h = std::clamp((all >> 6) + f.x[k] + c.x[k] + l.x[k], 0, 127);
            ctx.h[k] = u8(h * h >> 7);
        }
        int more[Width];
        for (int k = 0; k < Width; ++k) {
            more[k] = layers.deep[0].bias[k];
            for (int i = 0; i < Width; ++i) more[k] += ctx.h[i] * layers.deep[0].weight[i / 4][k][i % 4];
        }
        for (int j = 0; j < Mixes; ++j) for (int i = 0; i < Width; ++i) {
            const int k = column(i);
            int u = mix.bias[j][i];
            for (int g = 0; g < Streams; ++g) u += mix.weight[j][g / 4][i][g % 4] * x[g][k];
            const int v = std::clamp(u >> 6, 0, 127);
            r[j * Width + k] = u8(v), q[j * Width + k] = u8(v * v >> 7);
            more[k] += mix.inject[i][j] * v;
        }
        for (int k = 0; k < Width; ++k) ctx.h[Width + k] = u8(std::clamp(more[k] >> 6, 0, 127));
#endif
        layers.deep[1].forward(ctx.h + Width, ctx.h + 2 * Width);
        layers.deep[2].forward(ctx.h + 2 * Width, ctx.h + 3 * Width);
        return layers.bias + dot<4 * Width>(ctx.h, layers.out) + dot<Mixes * Width>(r, mix.linear) + dot<Mixes * Width>(q, mix.square);
    }
};
constexpr size_t ValueBytes = 1159264 + sizeof(ValueWeights::role) + sizeof(ValueWeights::shift) + sizeof(ValueWeights::part) + sizeof(ValueWeights::scale) + sizeof(ValueWeights::add) + sizeof(ValueWeights::lift);
static_assert(ValueBytes == 1194272 + 4352);
}  // namespace pivot
