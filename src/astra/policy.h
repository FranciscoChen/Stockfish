// SPDX-License-Identifier: GPL-3.0-or-later
// Astra Pivot Policy (ASTRA-PIVOT-POLICY.md). A move is scored for how it changes the jobs of the pieces, with weights the board chooses.
// It shares only the value's attack maps: works alone, and gives the same numbers when they are passed on.
#pragma once
#include "value.h"
#include <bit>
#include <memory>

namespace pivot {
struct alignas(32) Wide { i8 w[2 * Width]; };
struct PolicyWeights {
    Row  target[14 * 64 * 6], place[12 * 64];
    i8   weight[Width][2 * Width][4];  // 128 inputs, 64 outputs
    i32  bias[Bands][2 * Width];
    Wide context[4 * 8 + 8 + 100 + 1];
    Row  origin[6 * 64], destination[6 * 64], direction[15 * 15], leave[2][64], arrive[2][64], ray[2][256], event[6 * 6 * 2 * 2], cover[6 * 64], special[7 * 64];
    alignas(32) i16 start[2 * Width], rest[Width];  // where a side's sums and a move's start: 64 and 48 before training's normalization
    PolicyWeights() { plain(); }
    void plain() { std::fill_n(start, 2 * Width, i16(64)), std::fill_n(rest, Width, i16(48)); }

    void init(Seed& rng) {
        rng.rows(target, -15, 15); rng.rows(place, -15, 15);
        rng.fill(weight, -12, 12); rng.fill(bias, -2000, 2000);
        for (auto& c : context) rng.fill(c.w, -8, 8);
        for (auto* t : {origin, destination}) for (int i = 0; i < 384; ++i) rng.fill(t[i].w, -10, 10);
        rng.rows(direction, -10, 10); rng.rows(event, -10, 10); rng.rows(cover, -10, 10); rng.rows(special, -10, 10);
        for (int s : {0, 1}) rng.rows(leave[s], -10, 10), rng.rows(arrive[s], -10, 10), rng.rows(ray[s], -10, 10);
    }

    // The attack maps without the value: the same loops as ValueWeights::map, nothing added up.
    static void maps(const Position& p, Context& ctx, Bitboard* passed) {
        const Color us = p.side_to_move();
        const auto occ = p.pieces();
        Bitboard lines[8]{};
        for (int side : {0, 1}) {
            const Color c = Color(us ^ side);
            Bitboard hit[6]{};
            ctx.all[side] = 0;
            for (int t = PAWN; t <= KING; ++t) {
                Bitboard twice = 0;
                for (Bitboard b = p.pieces(c, PieceType(t)); b;) {
                    const Square q = pop_lsb(b);
                    const auto a = t == PAWN ? attacks_bb(PAWN, q, c) : attacks_bb(PieceType(t), q, occ);
                    ctx.moves[q] = a;
                    twice |= hit[t - 1] & a, hit[t - 1] |= a;
                    if (t >= BISHOP && t <= QUEEN) lines[3 * side + t - BISHOP] |= attacks_bb(PieceType(t), q, occ ^ (a & occ)) & ~a;
                }
                ctx.twice[side][t - 1] = twice;
                ctx.all[side] |= hit[t - 1];
            }
            lines[6 + side] = p.blockers_for_king(c);
            pack(hit, ctx.direct[side]);
            const Bitboard stop = road(p.pieces(~c, PAWN), ~c);
            passed[c] = p.pieces(c, PAWN) & ~(stop | adjacent(stop));
        }
        pack(lines, ctx.through);
    }

    // The first two recapture bounds, compiled. A bit says which ray or pin would invalidate the shortcut (Astra's, unchanged).
    enum { Consult = 1, EnemyPin = 2, OurLine = 4, EnemyLine = 8, OurPin = 16, Loss = 32 };
    struct Verdicts {
        u8 at[8][8][8][8]{};
        constexpr Verdicts() {
            for (int t = 1; t <= 6; ++t) for (int v = 0; v <= 6; ++v) for (int a = 0; a < 7; ++a) for (int d = 0; d < 7; ++d) {
                const int s = PieceValue[t] - PieceValue[v];
                at[t][v][a][d] = s <= 0 ? 0 : a == 6 ? EnemyLine : d == 6 ? EnemyPin | OurLine | EnemyLine | Loss : a < 5 && PieceValue[a + 1] < s ? EnemyPin | Loss
                               : a < 5 && d < 5 && PieceValue[a + 1] >= s + PieceValue[d + 1] ? EnemyPin | EnemyLine | OurPin : Consult;
            }
        }
    };

    struct Board {
        const Position& p;
        const Context&  ctx;
        Color           us;
        int             flip, pinners;
        Bitboard        occ, one, two, home, ready = 0;
        const Row*      on[64];
        Sum             base[16];  // by source: all that does not depend on where it goes
        u8              slot[64], before[64];
        int             slots = 0;
        alignas(32) i8 g[Width], w[Width];
    };

    static bool loses(const Board& b, Move m, int defenders) {
        static constexpr Verdicts table{};
        const auto a = m.from_sq(), to = m.to_sq();
        const auto& c = b.ctx;
        const int flags = b.pinners + int(bool(c.through[to] & 7)) * OurLine + int(bool(c.through[to] & 56) & bool(c.all[1] & a)) * EnemyLine;
        const int code = table.at[type_of(b.p.piece_on(a))][type_of(b.p.piece_on(to))][std::countr_zero(64u | c.direct[1][to])][std::countr_zero(64u | unsigned(defenders))];
        return (flags & code) ? !b.p.see_ge(m) : code >= Loss;
    }

    void prepare(Board& b, const Bitboard* passed) const {
        const auto& p = b.p;
        const auto& c = b.ctx;
        b.us = p.side_to_move(), b.flip = 56 * b.us, b.occ = p.pieces();
        const auto king = p.square<KING>(~b.us);
        b.one = attacks_bb(KING, king), b.two = Ring2[king], b.home = attacks_bb(KING, p.square<KING>(b.us));
        b.pinners = Consult + int(bool(p.pinners(b.us))) * EnemyPin + int(bool(p.pinners(~b.us))) * OurPin;
        alignas(32) u8 u[2][2 * Width];
        for (int side : {0, 1}) {
            const Color col = Color(b.us ^ side);
            Bitboard more = 0;
            for (auto t : c.twice[side]) more |= t;
#if TRIAL_SIMD
            __m256i sum[2][2]{};  // eight rows of at most 15 fit a byte
            int n = 0;
#else
            int sum[2 * Width]{};
#endif
            for (int t = PAWN; t <= KING; ++t) for (auto men = p.pieces(col, PieceType(t)); men;) {
                const Square q = pop_lsb(men);
                const int kind = 6 * side + t - 1, at = int(q) ^ b.flip, d = c.direct[side][q];
                const int cover = !d ? 0 : (d & (d - 1)) || (more & q) ? 2 : 1;
                const Row* r = b.on[q] = &target[((t == PAWN && (passed[col] & q) ? 12 + side : kind) * 64 + at) * 6 + 3 * bool(c.all[1 - side] & q) + cover];
                const Row* s = &place[kind * 64 + at];
#if TRIAL_SIMD
                sum[n >> 3][0] = _mm256_add_epi8(sum[n >> 3][0], read32(r->w)), sum[n >> 3][1] = _mm256_add_epi8(sum[n >> 3][1], read32(s->w)), ++n;
#else
                for (int k = 0; k < Width; ++k) sum[k] += r->w[k], sum[Width + k] += s->w[k];
#endif
            }
#if TRIAL_SIMD
            const auto ones = _mm256_set1_epi8(1);
            for (int k : {0, 1}) {
                const auto low = read32(start + k * Width), high = read32(start + k * Width + 16);  // in the order the byte halves unpack to
                const auto lo = _mm256_add_epi16(_mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(sum[0][k], sum[1][k])), _mm256_permute2x128_si256(low, high, 0x20));
                const auto hi = _mm256_add_epi16(_mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(sum[0][k], sum[1][k])), _mm256_permute2x128_si256(low, high, 0x31));
                write32(u[side] + k * Width, _mm256_max_epi8(_mm256_packs_epi16(lo, hi), _mm256_setzero_si256()));
            }
#else
            for (int k = 0; k < 2 * Width; ++k) u[side][k] = u8(std::clamp(start[k] + sum[k], 0, 127));
#endif
        }
        alignas(32) u8 x[4 * Width];
        for (int z = 0; z < 4; ++z) for (int k = 0; k < Width; ++k) x[z * Width + k] = u8(u[z / 2][k] * u[z % 2][Width + k] >> 7);
        alignas(32) i32 out[2 * Width];
        std::copy_n(bias[(popcount(b.occ) - 1) / 4], 2 * Width, out);
        const auto add = [&](int row) { for (int k = 0; k < 2 * Width; ++k) out[k] += 64 * context[row].w[k]; };
        if (p.can_castle(ANY_CASTLING)) for (int i = 0; i < 4; ++i) {
            const auto cr = CastlingRights(1 << (i ^ (2 * b.us)));
            if (p.can_castle(cr)) add(8 * i + file_of(p.castling_rook_square(cr)));
        }
        if (p.ep_square() != SQ_NONE) add(32 + file_of(p.ep_square()));
        add(40 + std::min(p.rule50_count(), 99));
        if (p.checkers()) add(140);
#if TRIAL_SIMD
        __m256i s[8];
        for (int k = 0; k < 8; ++k) s[k] = read32(out + 8 * k);
        const auto ones = _mm256_set1_epi16(1);
        for (int i = 0; i < Width; ++i) {
            i32 four;
            std::memcpy(&four, x + 4 * i, 4);
            const auto v = _mm256_set1_epi32(four);
            for (int k = 0; k < 8; ++k) s[k] = _mm256_add_epi32(s[k], _mm256_madd_epi16(_mm256_maddubs_epi16(v, read32(weight[i] + 8 * k)), ones));
        }
        for (auto& k : s) k = _mm256_srai_epi32(k, 6);
        const auto order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7), least = _mm256_set1_epi8(-127);
        const auto pack4 = [&](const __m256i* v) { return _mm256_max_epi8(_mm256_permutevar8x32_epi32(_mm256_packs_epi16(_mm256_packs_epi32(v[0], v[1]), _mm256_packs_epi32(v[2], v[3])), order), least); };
        write32(b.g, pack4(s)), write32(b.w, pack4(s + 4));
#else
        for (int k = 0; k < 2 * Width; ++k) {
            for (int i = 0; i < 4 * Width; ++i) out[k] += x[i] * weight[i / 4][k][i % 4];
            (k < Width ? b.g[k] : b.w[k - Width]) = i8(std::clamp(out[k] >> 6, -127, 127));
        }
#endif
    }

    // Rows added as bytes: four of at most 31, or eight contacts of at most 15, never leave a byte.
    struct Bytes {
#if TRIAL_SIMD
        __m256i x = _mm256_setzero_si256();
        void add(const Row& r) { x = _mm256_add_epi8(x, read32(r.w)); }
#else
        int x[Width]{};
        void add(const Row& r) { for (int k = 0; k < Width; ++k) x[k] += r.w[k]; }
#endif
    };
    // z +- a + b, in the order the byte halves unpack to.
    static void join(Sum& z, const Bytes& a, const Bytes& b, int sign = 1) {
#if TRIAL_SIMD
        const auto one = _mm256_set1_epi8(1), s = _mm256_sign_epi8(a.x, _mm256_set1_epi8(char(sign)));
        const auto lo = _mm256_unpacklo_epi8(s, b.x), hi = _mm256_unpackhi_epi8(s, b.x);
        write32(z.x, _mm256_add_epi16(read32(z.x), _mm256_maddubs_epi16(one, lo))), write32(z.x + 16, _mm256_add_epi16(read32(z.x + 16), _mm256_maddubs_epi16(one, hi)));
#else
        for (int k = 0; k < Width; ++k) z.x[k] = i16(z.x[k] + sign * a.x[k] + b.x[k]);
#endif
    }
    void contacts(const Board& b, Bitboard targets, Bytes& s) const { while (targets) s.add(*b.on[pop_lsb(targets)]); }
    static int zones(Bitboard reach, Bitboard one, Bitboard two, Bitboard home) { return bool(reach & one) + 2 * bool(reach & two) + 4 * bool(reach & home); }

    void departure(Board& b, Square a, int moved, Bitboard from, Sum& z) const {
#if TRIAL_SIMD
        write32(z.x, _mm256_permute2x128_si256(read32(rest), read32(rest + 16), 0x20)), write32(z.x + 16, _mm256_permute2x128_si256(read32(rest), read32(rest + 16), 0x31));
#else
        std::copy_n(rest, Width, z.x);
#endif
        Bytes old, rows;
        contacts(b, from & b.occ, old);
        rows.add(origin[(moved - 1) * 64 + (int(a) ^ b.flip)]), rows.add(leave[0][b.ctx.direct[0][a]]), rows.add(leave[1][b.ctx.direct[1][a]]), rows.add(ray[0][b.ctx.through[a]]);
        join(z, old, rows, -1);
    }

    template<bool Normal> int score(Board& b, Move m) const {
        const auto& p = b.p;
        const auto& c = b.ctx;
        const Square a = m.from_sq(), raw = m.to_sq();
        const bool castle = !Normal && m.type_of() == CASTLING, passing = !Normal && m.type_of() == EN_PASSANT;
        const auto to = castle ? relative_square(b.us, raw > a ? SQ_G1 : SQ_C1) : raw;
        const int moved = type_of(p.piece_on(a)), next = !Normal && m.type_of() == PROMOTION ? int(m.promotion_type()) : moved;
        const int victim = castle ? 0 : passing ? int(PAWN) : int(type_of(p.piece_on(raw)));
        int support = c.direct[0][to] & ~(int(bool(c.moves[a] & ~c.twice[0][moved - 1] & to)) << (moved - 1));
        Bitboard still = b.occ & ~square_bb(a) & ~square_bb(raw), reach, home = b.home;
        Bytes now, one, two;
        Sum z;
        int was;
        if (castle) {
            const auto rook = relative_square(b.us, raw > a ? SQ_F1 : SQ_D1);
            support &= ~(int(bool(c.moves[raw] & ~c.twice[0][ROOK - 1] & to)) << (ROOK - 1));
            const auto occ = still | to | rook, k = attacks_bb(KING, to), r = attacks_bb(ROOK, rook, occ);
            Bytes tower, before;
            departure(b, a, moved, c.moves[a] & ~square_bb(raw), z);
            contacts(b, c.moves[raw] & still, before), contacts(b, k & still, now), contacts(b, r & still, tower);
            join(z, before, tower, -1);
            reach = k | r, was = zones(c.moves[a] | c.moves[raw], b.one, b.two, b.home);
        } else {
            if (!(b.ready & a)) {
                b.ready |= a, b.slot[a] = u8(b.slots++);
                departure(b, a, moved, c.moves[a], b.base[b.slot[a]]);
                b.before[a] = u8(zones(c.moves[a], b.one, b.two, b.home));
            }
            if (passing) still &= ~square_bb(make_square(file_of(raw), rank_of(a)));
            z = b.base[b.slot[a]], was = b.before[a];
            reach = next == PAWN ? attacks_bb(PAWN, to, b.us) : attacks_bb(PieceType(next), to, still | to);
            contacts(b, reach & still, now);
        }
        if (moved == KING) home = attacks_bb(KING, to);
        const bool check = Normal && !(p.blockers_for_king(~b.us) & a) ? bool(p.check_squares(PieceType(moved)) & raw) : p.gives_check(m);
        const int from = int(a) ^ b.flip, at = int(to) ^ b.flip;
        one.add(destination[(next - 1) * 64 + at]), one.add(direction[(at / 8 - from / 8 + 7) * 15 + at % 8 - from % 8 + 7]), one.add(arrive[0][support]), one.add(arrive[1][c.direct[1][to]]);
        two.add(ray[1][c.through[to]]), two.add(event[((next - 1) * 6 + victim) * 4 + 2 * check + (Normal && loses(b, m, support))]);
        two.add(cover[(next - 1) * 64 + was + 8 * zones(reach, b.one, b.two, home)]);
        if (!Normal) two.add(special[(castle ? int(raw < a) : passing ? 2 : 3 + next - KNIGHT) * 64 + (int(raw) ^ b.flip)]);
#if TRIAL_SIMD
        const auto ones = _mm256_set1_epi8(1), wide = _mm256_set1_epi16(1), zero = _mm256_setzero_si256();
        const auto lo = _mm256_add_epi16(_mm256_add_epi16(read32(z.x), _mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(one.x, two.x))), _mm256_srai_epi16(_mm256_unpacklo_epi8(zero, now.x), 8));
        const auto hi = _mm256_add_epi16(_mm256_add_epi16(read32(z.x + 16), _mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(one.x, two.x))), _mm256_srai_epi16(_mm256_unpackhi_epi8(zero, now.x), 8));
        const auto h = _mm256_max_epi8(_mm256_packs_epi16(lo, hi), zero);
        const auto u = _mm256_unpacklo_epi8(h, zero), v = _mm256_unpackhi_epi8(h, zero);
        const auto q = _mm256_packus_epi16(_mm256_srli_epi16(_mm256_mullo_epi16(u, u), 7), _mm256_srli_epi16(_mm256_mullo_epi16(v, v), 7));
        return reduce(_mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(h, read32(b.g)), wide), _mm256_madd_epi16(_mm256_maddubs_epi16(q, read32(b.w)), wide)));
#else
        int sum = 0;
        for (int k = 0; k < Width; ++k) {
            const int h = std::clamp(z.x[k] + now.x[k] + one.x[k] + two.x[k], 0, 127);
            sum += h * b.g[k] + (h * h >> 7) * b.w[k];
        }
        return sum;
#endif
    }

    // passed: the value's (State::pawns.passed) or maps()'s.
    void logits(const Position& p, const Context& ctx, const Bitboard* passed, const Move* moves, int n, int* out) const {
        Board b{p, ctx};
        prepare(b, passed);
        for (int i = 0; i < n; ++i) out[i] = moves[i].type_of() == NORMAL ? score<true>(b, moves[i]) : score<false>(b, moves[i]);
    }
    void alone(const Position& p, Context& ctx, const Move* moves, int n, int* out) const {
        Bitboard passed[2];
        maps(p, ctx, passed);
        logits(p, ctx, passed, moves, n, out);
    }
};
constexpr size_t PolicyBytes = sizeof(PolicyWeights);
static_assert(PolicyBytes == 303456 + (32 - 303456 % 32) % 32 + 192);

struct Model {
    std::unique_ptr<ValueWeights>  value  = std::make_unique<ValueWeights>();
    std::unique_ptr<PolicyWeights> policy = std::make_unique<PolicyWeights>();
    std::unique_ptr<State[]>       stack  = std::make_unique<State[]>(MAX_PLY + 1);
    Context context, own;
    int     last = 0;
    void init() { Seed rng; value->init(rng), policy->init(rng); }
    int  eval(const Position& p, int ply) {
        last = ply;
        value->advance(stack[ply], ply ? &stack[ply - 1] : nullptr, p);
        return value->evaluate(stack[ply], p, context);
    }
    void logits(const Position& p, const Move* list, int n, int* out) const { policy->logits(p, context, stack[last].pawns.passed, list, n, out); }
    void alone(const Position& p, const Move* list, int n, int* out) { policy->alone(p, own, list, n, out); }
};
}  // namespace pivot
