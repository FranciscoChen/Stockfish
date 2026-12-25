// SPDX-License-Identifier: GPL-3.0-or-later
// What can be named about a position, beside the piece interactions: space, material imbalance and, for each side, one
// sum of what it can do against the other and his king. All speak to the hidden layers of both heads.
#pragma once
#include "kernel.h"
#include "../../tools/net_record.h"
#include <array>
#include <cmath>
#include <cstring>

#ifndef SAFETY_LANES
#define SAFETY_LANES 64
#endif

namespace astra63 {
struct Experts {
    static constexpr int Lanes = 32, Safety = SAFETY_LANES;
    static constexpr int SpaceRows = 2 * 3 * 4 * 24, Rows = SpaceRows, Imbalance = 2916;
    static constexpr int Offsets = 2 * 6 * 225, Squares = 64, Sliders = 3 * 2 * 4;
    // What a side can do, by row: a piece's reach, its stand, its lines to the king; a pawn; the king's room; all safe
    // moves; the mix of attackers; the colours of squares; whether a passed pawn survives and what it costs him; how many
    // problems he has at once.
    static constexpr int Stand = 576, Lines = Stand + 96, Pawns = Lines + 216, Room = Pawns + 240, Total = Room + 48, Mix = Total + 64,
                         Colours = Mix + 128, Passers = Colours + 720, Burden = Passers + 720, Choice = Burden + 432, ActRows = Choice + 128,
                         ActAt = Offsets + Squares + Sliders, KingRows = ActAt + ActRows;

    char   magic[8];
    float  group[2][4][Lanes];             // the interactions of our army and of theirs, for a and for d
    int8_t row[Rows][2][Lanes];            // 1/256
    int8_t imbalance[Imbalance][2][Lanes];
    int8_t king[KingRows][Safety];         // 1/127
    int8_t safety[2][3][Safety / 2][Lanes][2];  // 1/64, by expert, side (against their king, ours, both) and pairs of lanes

    bool valid() const {
        if (std::memcmp(magic, "EXPERTS4", 8)) return false;
        for (auto& e : group) for (auto& g : e) for (float x : g) if (!(std::abs(x) <= 4)) return false;
        return true;
    }
#if defined(__AVX2__)
    static __m256i wide(const int8_t* p) { return _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))); }
#endif
    template<int L> struct Sum {  // int8 rows, summed in registers
#if defined(__AVX2__)
        __m256i r[L / 16];
        Sum() { for (auto& x : r) x = _mm256_setzero_si256(); }
        void add(const int8_t* p) { for (int j = 0; j < L / 16; ++j) r[j] = _mm256_add_epi16(r[j], wide(p + 16 * j)); }
        void store(int16_t* out) const { for (int j = 0; j < L / 16; ++j) _mm256_store_si256(reinterpret_cast<__m256i*>(out + 16 * j), r[j]); }
#else
        int16_t r[L]{};
        void add(const int8_t* p) { for (int j = 0; j < L; ++j) r[j] += p[j]; }
        void store(int16_t* out) const { std::memcpy(out, r, sizeof r); }
#endif
    };
    static Stockfish::Bitboard fill(Stockfish::Bitboard x, int c) {
        if (c == Stockfish::WHITE) { x |= x << 8; x |= x << 16; x |= x << 32; }
        else { x |= x >> 8; x |= x >> 16; x |= x >> 32; }
        return x;
    }
    // Where a piece stands as seen from the king of side c, at any distance.
    static int seen(int c, int king, int o, int type, int square) {
        const int f = 56 * c, k = king ^ f, x = square ^ f;
        return (o * 6 + type) * 225 + (x / 8 - k / 8 + 7) * 15 + x % 8 - k % 8 + 7;
    }
    // For each king the sum over all other pieces, kept up to date move by move. A king's own move starts it afresh.
    using KingSums = int16_t[2][Safety];
    template<int Sign> void move(int16_t* v, const int8_t* p) const {
#if defined(__AVX2__)
        for (int j = 0; j < Safety; j += 16) {
            auto* a = reinterpret_cast<__m256i*>(v + j); const auto x = _mm256_loadu_si256(a);
            _mm256_storeu_si256(a, Sign > 0 ? _mm256_add_epi16(x, wide(p + j)) : _mm256_sub_epi16(x, wide(p + j)));
        }
#else
        for (int j = 0; j < Safety; ++j) v[j] += Sign * p[j];
#endif
    }
    void rebuild(int16_t* v, const Stockfish::Net::Board& b, int c) const {
        using namespace Stockfish;
        const int q = lsb(b.by[c][KING]); Sum<Safety> t; t.add(king[Offsets + (q ^ (56 * c))]);
        for (int o : {0, 1}) for (int j = PAWN; j <= KING - !o; ++j) for (auto m = b.by[c ^ o][j]; m;) t.add(king[seen(c, q, o, j - 1, pop_lsb(m))]);
        alignas(32) int16_t u[Safety]; t.store(u); std::memcpy(v, u, sizeof u);
    }
    void advance(KingSums& s, const Stockfish::Net::Board& a, const Stockfish::Net::Board& b) const {
        using namespace Stockfish;
        for (int c : {0, 1}) {
            if (a.by[c][KING] != b.by[c][KING]) { rebuild(s[c], b, c); continue; }
            const int q = lsb(b.by[c][KING]);
            for (int o : {0, 1}) for (int j = PAWN; j <= KING - !o; ++j) {
                const Bitboard x = a.by[c ^ o][j], y = b.by[c ^ o][j]; if (x == y) continue;
                for (auto m = x & ~y; m;) move<-1>(s[c], king[seen(c, q, o, j - 1, pop_lsb(m))]);
                for (auto m = y & ~x; m;) move<1>(s[c], king[seen(c, q, o, j - 1, pop_lsb(m))]);
            }
        }
    }
    // Every piece's attacks, looked up once for all experts.
    struct Sight {
        using Bitboard = Stockfish::Bitboard;
        struct Piece { Stockfish::Square at; int type; Bitboard reach; } piece[2][32];
        int      n[2]{};
        Bitboard by[2][7]{}, all[2]{}, one[2]{}, two[2]{}, paired[2]{};  // by type; covered at least once, twice, by two pawns
        Bitboard zone[2], jumps[2], seen[2][2], open[2][2]; // each king's zone, where knights, rooks and bishops hit it (through all, now)
        int      hold[2][2][2]{}, near[2][2][2]{};         // attacks of a side on the light and dark squares of a side's half and king's zone
        explicit Sight(const Stockfish::Net::Board& b) {
            using namespace Stockfish; using namespace Stockfish::Attacks;
            constexpr Bitboard A = 0x0101010101010101ull, H = A << 7;
            struct Around { Bitboard zone, jumps, seen[2]; };
            static const auto around = [] {
                std::array<Around, 64> t{};
                for (int q = 0; q < 64; ++q) {
                    t[q].zone = attacks_bb(KING, Square(q)) | Square(q);
                    for (auto m = t[q].zone; m;) { const Square z = pop_lsb(m); t[q].jumps |= attacks_bb(KNIGHT, z); t[q].seen[0] |= attacks_bb(ROOK, z, 0); t[q].seen[1] |= attacks_bb(BISHOP, z, 0); }
                }
                return t;
            }();
            for (int c : {0, 1}) {
                const Bitboard P = b.by[c][PAWN], left = c == WHITE ? (P & ~A) << 7 : (P & ~A) >> 9, right = c == WHITE ? (P & ~H) << 9 : (P & ~H) >> 7;
                by[c][PAWN] = one[c] = left | right; two[c] = paired[c] = left & right;
                for (int j = KNIGHT; j <= KING; ++j) for (auto m = b.by[c][j]; m && n[c] < 32;) {
                    const Square s = pop_lsb(m); const Bitboard r = attacks_bb(PieceType(j), s, b.occ);
                    piece[c][n[c]++] = {s, j, r}; by[c][j] |= r; two[c] |= one[c] & r; one[c] |= r;
                }
                all[c] = one[c];
                const auto& t = around[lsb(b.by[c][KING])]; zone[c] = t.zone; jumps[c] = t.jumps; seen[c][0] = t.seen[0]; seen[c][1] = t.seen[1]; open[c][0] = open[c][1] = 0;
                for (auto m = zone[c]; m;) { const Square z = pop_lsb(m); open[c][0] |= attacks_bb(ROOK, z, b.occ); open[c][1] |= attacks_bb(BISHOP, z, b.occ); }
            }
            constexpr Bitboard Dark = 0xAA55AA55AA55AA55ull;
            const auto count = [&](int c, Bitboard r) { for (int k : {0, 1}) {
                const Bitboard f = r & (k == WHITE ? 0xFFFFFFFFull : 0xFFFFFFFF00000000ull), z = r & zone[k]; const int fd = popcount(f & Dark), zd = popcount(z & Dark);
                hold[c][k][1] += fd; hold[c][k][0] += popcount(f) - fd; near[c][k][1] += zd; near[c][k][0] += popcount(z) - zd; } };
            for (int c : {0, 1}) { count(c, by[c][PAWN]); count(c, paired[c]); for (int i = 0; i < n[c]; ++i) if (piece[c][i].type != KING) count(c, piece[c][i].reach); }
        }
    };
    // What side o can do against side c and his king.
    template<class F> static void act(const Stockfish::Net::Board& b, const Sight& v, int c, int stage, F add) {
        using namespace Stockfish; using namespace Stockfish::Attacks;
        constexpr Bitboard A = 0x0101010101010101ull, H = A << 7, Dark = 0xAA55AA55AA55AA55ull;
        const auto hits = [](int k, Bitboard z) { return k == WHITE ? pawn_attacks_bb<WHITE>(z) : pawn_attacks_bb<BLACK>(z); };
        const int o = c ^ 1; const Square q = lsb(b.by[c][KING]), k = lsb(b.by[o][KING]); const auto &t = v.by[c], &u = v.by[o];
        const Bitboard zone = v.zone[c], foe = b.all(o), own = b.all(c), P = b.by[c][PAWN], Q = b.by[o][PAWN], far = c == WHITE ? 0xFFFFFFFFull : 0xFFFFFFFF00000000ull;
        const Bitboard minor = t[PAWN] | t[KNIGHT] | t[BISHOP], bad[7] = {0, 0, t[PAWN], t[PAWN], minor, minor | t[ROOK], v.all[c]}, chase = hits(c, fill(P, c)), jumps = v.jumps[c];
        const auto &seen = v.seen[c], &open = v.open[c];
        const Bitboard duty = foe & ~b.by[o][KING] & v.all[c] & v.one[o] & ~v.two[o]; Bitboard pinned = 0;
        for (auto m = (attacks_bb(ROOK, k, 0) & (b.by[c][ROOK] | b.by[c][QUEEN])) | (attacks_bb(BISHOP, k, 0) & (b.by[c][BISHOP] | b.by[c][QUEEN])); m;) {
            const Bitboard line = between_bb(pop_lsb(m), k) & b.occ & ~b.by[o][KING]; if (line && !more_than_one(line)) pinned |= line & foe;
        }
        int total = 0, kinds = bool(Q & (zone | (o == WHITE ? zone >> 8 | zone >> 16 : zone << 8 | zone << 16)));
        for (int i = 0; i < v.n[o]; ++i) {
            const auto& x = v.piece[o][i]; const int j = x.type; if (j == KING) continue;
            const Square s = x.at; const Bitboard r = x.reach, go = r & ~foe & ~bad[j], near = j == KNIGHT ? jumps : (j != ROOK ? open[1] : 0) | (j != BISHOP ? open[0] : 0);
            int d = 3;  // moves to the king's zone
            if (r & zone) d = 0;
            else if (go & near) d = 1;
            else if (j != KNIGHT) d = (go | s) & ((j != ROOK ? seen[1] : 0) | (j != BISHOP ? seen[0] : 0)) ? 2 : 3;
            else { const Bitboard safe = jumps & ~t[PAWN]; if (r & safe) d = 2; else for (auto m = go; m;) if (attacks_bb(KNIGHT, pop_lsb(m)) & safe) { d = 2; break; } }
            const int moves = popcount(go), held = pinned & s ? 2 : bool(r & duty), over = popcount(go & far); if (!held) total += moves; if (d < 2) kinds |= 1 << (j - 1);
            add((((j - KNIGHT) * 4 + d) * 4 + (moves < 2 ? 0 : moves < 5 ? 1 : moves < 9 ? 2 : 3)) * 9 + held * 3 + (over ? over > 3 ? 2 : 1 : 0));
            const int level = t[PAWN] & s ? 0 : (t[KNIGHT] | t[BISHOP]) & s ? 1 : chase & s ? 2 : 3, away = std::abs(s % 8 - q % 8);
            add(Stand + ((j - KNIGHT) * 4 + level) * 6 + bool(far & s) * 3 + (away < 3 ? 0 : away < 5 ? 1 : 2));
            if (j != KNIGHT) for (int e : {0, 1}) {
                if (j == (e ? ROOK : BISHOP) || !(seen[e] & s)) continue;
                const Bitboard line = attacks_bb(e ? BISHOP : ROOK, s, 0); const int kind = j == BISHOP ? 0 : j == ROOK ? 1 : 2 + e;
                for (auto h = line & zone; h;) {
                    const Square z = pop_lsb(h); const Bitboard way = between_bb(s, z); if (more_than_one(way & zone)) continue;  // the zone's first square on this line
                    const Bitboard in = way & b.occ & ~square_bb(z); const bool atKing = line & q && (between_bb(s, q) & z);
                    add(Lines + (((kind * 2 + atKing) * 3 + std::min(2, popcount(in & foe & ~Q))) * 3 + std::min(2, popcount(in & Q))) * 3 + std::min(2, popcount(in & own)));
                }
            }
        }
        for (auto m = Q; m;) {
            const Square s = pop_lsb(m); const Bitboard Z = o == WHITE ? square_bb(s) << 8 : square_bb(s) >> 8; const bool sound = !(t[PAWN] & Z) ? !(v.all[c] & Z) || (v.all[o] & Z) : bool(u[PAWN] & Z);
            const int state = P & Z ? 0 : b.occ & Z ? 1 : !sound ? 2 : hits(o, Z) & P ? 4 : 3;
            add(Pawns + ((std::min(3, std::abs(s % 8 - q % 8)) * 6 + (s ^ (56 * o)) / 8 - 1) * 5 + state) * 2 + bool(u[PAWN] & s));
        }
        Bitboard room = square_bb(k);
        for (int i = 0; i < 6; ++i) { Bitboard w = room | (room & ~A) >> 1 | (room & ~H) << 1; w |= w << 8 | w >> 8; w = (w & ~v.all[c] & ~Q) | room; if (w == room) break; room = w; }
        const int area = popcount(room); add(Room + (stage * 6 + (area < 3 ? 0 : area < 7 ? 1 : area < 13 ? 2 : area < 22 ? 3 : area < 34 ? 4 : 5)) * 2 + bool(b.by[c][QUEEN]));
        const Bitboard passed = Q & ~fill((o == WHITE ? P >> 8 : P << 8) | hits(c, P), c), ours = u[KNIGHT] | u[BISHOP] | u[ROOK] | u[QUEEN] | u[KING];
        for (auto m = passed; m;) {
            const Square s = pop_lsb(m); const Bitboard S = square_bb(s), stop = o == WHITE ? S << 8 : S >> 8, beside = ((S & ~A) >> 1) | ((S & ~H) << 1), path = fill(stop, o); const int r = (s ^ (56 * o)) / 8, off = std::abs(q % 8 - s % 8);
            const int hold = (beside | beside << 8 | beside >> 8) & passed ? 4 : bool(ours & (S | stop)) + 2 * bool(u[PAWN] & S), threat = v.all[c] & S ? 2 : std::max(off, std::abs(q / 8 - s / 8)) < 4 ? 1 : 0;
            const int way = !(path & b.occ) ? int(bool(stop & v.all[c] & ~v.all[o]) || bool(stop & t[PAWN])) : stop & own ? 2 : 3;
            add(Passers + ((((r - 1) * 5 + hold) * 3 + threat) * 4 + way) * 2 + (stage > 1));
            int busy = bool(stop & own & ~P); for (int j = KNIGHT; j <= KING; ++j) busy += bool(t[j] & (S | stop));
            const bool late = std::max(off, 7 - (q ^ (56 * o)) / 8) > std::min(5, 7 - r) + (b.stm == c);
            add(Burden + ((((r - 1) * 2 + late) * 3 + (off < 3 ? 0 : off < 5 ? 1 : 2)) * 3 + std::min(2, busy)) * 4 + stage);
        }
        // His problems, of which he can solve one a move: men that can be taken, an attacked king, a far passed pawn.
        const Bitboard loose = own & ~b.by[c][KING] & ((v.one[o] & ~v.one[c]) | (v.two[o] & ~v.two[c] & ~t[PAWN]) | (u[PAWN] & ~P)
                               | ((u[KNIGHT] | u[BISHOP]) & (b.by[c][ROOK] | b.by[c][QUEEN])) | (u[ROOK] & b.by[c][QUEEN]));
        int near = 0; for (int j = KNIGHT; j <= QUEEN; ++j) near += bool(u[j] & zone);
        add(Choice + (((std::min(3, popcount(loose)) * 2 + (near > 1 && b.by[o][QUEEN])) * 2 + bool(passed & far)) * 2 + (b.stm == c)) * 4 + stage);
        for (int dark : {0, 1}) {
            const Bitboard shade = dark ? Dark : ~Dark; const int d = v.hold[o][c][dark] - v.hold[c][c][dark], z = v.near[o][c][dark] - v.near[c][c][dark], pawns = popcount(P & shade);
            add(Colours + (((bool(b.by[c][BISHOP] & shade) * 2 + bool(b.by[o][BISHOP] & shade)) * 2 + bool(shade & q)) * 3 + (pawns < 2 ? 0 : pawns < 4 ? 1 : 2)) * 30
                + (d < -8 ? 0 : d < -3 ? 1 : d < 1 ? 2 : d < 5 ? 3 : d < 10 ? 4 : 5) * 5 + (z < -3 ? 0 : z < 0 ? 1 : z < 2 ? 2 : z < 5 ? 3 : 4));
        }
        add(Total + std::min(63, total)); add(Mix + kinds * 4 + std::min(3, popcount((zone | (c == WHITE ? zone << 8 : zone >> 8)) & own & ~b.by[c][KING] & ~P)));
    }
    // Everything the experts add to the hidden layers of contacts and race.
    // Rows to add, fetched while the next facts are worked out and then summed in registers.
    struct Rowlist {
        const int8_t* row[128]; int n = 0;
        void add(const int8_t* p) {
            __builtin_prefetch(p);
            row[n++] = p;
        }
        template<int L> void sum(int16_t* v) const {  // onto v
#if defined(__AVX2__)
            for (int k = 0; k < L; k += 64) {
                auto* out = reinterpret_cast<__m256i*>(v + k); constexpr int R = std::min(L, 64) / 16;
                __m256i r[R]; for (int j = 0; j < R; ++j) r[j] = _mm256_loadu_si256(out + j);
                for (int i = 0; i < n; ++i) for (int j = 0; j < R; ++j) r[j] = _mm256_add_epi16(r[j], wide(row[i] + k + 16 * j));
                for (int j = 0; j < R; ++j) _mm256_storeu_si256(out + j, r[j]);
            }
#else
            for (int i = 0; i < n; ++i) for (int j = 0; j < L; ++j) v[j] += row[i][j];
#endif
        }
    };
    void eval(const Stockfish::Net::Board& b, const KingSums& sums, float (&h)[2][Lanes]) const {
        using namespace Stockfish;
        const int us = b.stm; Rowlist rows, aims[2];
        const Bitboard pawns[2] = {pawn_attacks_bb<WHITE>(b.by[WHITE][PAWN]), pawn_attacks_bb<BLACK>(b.by[BLACK][PAWN])};
        const int left = popcount(b.occ & ~(b.by[0][PAWN] | b.by[1][PAWN])) - 2, stage = left <= 2 ? 0 : left <= 6 ? 1 : left <= 10 ? 2 : 3;
        rows.add(imbalance[b.imbalance(us)][0]);
        const Sight sight(b);
        for (int p : {0, 1}) {
            const int c = us ^ p;
            const Bitboard mine = (fill(b.by[c][PAWN], 1 - c) | pawns[c]) & ~pawns[1 - c];
            constexpr Bitboard third[3] = {0x0707070707070707ull, 0x1818181818181818ull, 0xE0E0E0E0E0E0E0E0ull};
            for (int f = 0; f < 3; ++f) rows.add(row[((p * 3 + f) * 4 + stage) * 24 + std::min(23, popcount(mine & third[f]))][0]);
        }
        for (int p : {0, 1}) {  // the king of side c, seen from its own home rank
            const int c = us ^ p ^ 1; const Square q = lsb(b.by[c][KING]); auto& to = aims[p];
            const Bitboard lines = Attacks::attacks_bb(ROOK, q, 0), diags = Attacks::attacks_bb(BISHOP, q, 0);
            for (int j = BISHOP; j <= QUEEN; ++j) for (auto m = b.by[c ^ 1][j] & ((j != BISHOP ? lines : 0) | (j != ROOK ? diags : 0)); m;) {
                const Square x = pop_lsb(m);
                to.add(king[Offsets + Squares + ((j - BISHOP) * 2 + bool(diags & x)) * 4 + std::min(3, popcount(Attacks::between_bb(q, x) & b.occ & ~square_bb(x)))]);
            }
            act(b, sight, c, stage, [&](int i) { to.add(king[ActAt + i]); });
        }
        alignas(32) int16_t v[2 * Lanes]{}; rows.sum<2 * Lanes>(v);
        // Both sides' sums, clipped, squared and multiplied together.
        alignas(32) int16_t u[3][Safety];
        for (int p : {0, 1}) { std::memcpy(u[p], sums[us ^ p ^ 1], sizeof u[p]); aims[p].sum<Safety>(u[p]); }
#if defined(__AVX2__)
        const auto clip = [](const int16_t* x) { return _mm256_min_epi16(_mm256_set1_epi16(127), _mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(x)), _mm256_setzero_si256())); };
        for (int i = 0; i < Safety; i += 16) {
            const auto x = clip(u[0] + i), y = clip(u[1] + i);
            _mm256_store_si256(reinterpret_cast<__m256i*>(u[0] + i), _mm256_mullo_epi16(x, x));
            _mm256_store_si256(reinterpret_cast<__m256i*>(u[1] + i), _mm256_mullo_epi16(y, y));
            _mm256_store_si256(reinterpret_cast<__m256i*>(u[2] + i), _mm256_mullo_epi16(x, y));
        }
#else
        for (int i = 0; i < Safety; ++i) { const int x = std::clamp<int>(u[0][i], 0, 127), y = std::clamp<int>(u[1][i], 0, 127); u[0][i] = int16_t(x * x); u[1][i] = int16_t(y * y); u[2][i] = int16_t(x * y); }
#endif
        for (int e : {0, 1}) {
            alignas(32) int32_t total[Lanes];
#if defined(__AVX2__)
            // Read as bytes and in order: the table stays small enough for the nearest cache.
            __m256i r0 = _mm256_setzero_si256(), r1 = r0, r2 = r0, r3 = r0; const int8_t* x = &safety[e][0][0][0][0];
            for (int i = 0; i < 3 * Safety; i += 2, x += 2 * Lanes) {
                int32_t pair; std::memcpy(&pair, &u[0][0] + i, 4); const auto two = _mm256_set1_epi32(pair);
                r0 = _mm256_add_epi32(r0, _mm256_madd_epi16(two, wide(x))); r1 = _mm256_add_epi32(r1, _mm256_madd_epi16(two, wide(x + 16)));
                r2 = _mm256_add_epi32(r2, _mm256_madd_epi16(two, wide(x + 32))); r3 = _mm256_add_epi32(r3, _mm256_madd_epi16(two, wide(x + 48)));
            }
            auto* to = reinterpret_cast<__m256i*>(total); _mm256_store_si256(to, r0); _mm256_store_si256(to + 1, r1); _mm256_store_si256(to + 2, r2); _mm256_store_si256(to + 3, r3);
#else
            std::fill_n(total, Lanes, 0);
            for (int p : {0, 1, 2}) for (int i = 0; i < Safety; ++i) for (int j = 0; j < Lanes; ++j) total[j] += u[p][i] * safety[e][p][i / 2][j][i & 1];
#endif
            for (int j = 0; j < Lanes; ++j) h[e][j] = v[32 * e + j] * (1.f / 256) + total[j] * (1.f / (16129 * 64));
        }
    }
};
static_assert(sizeof(Experts) == 8 + 1024 + (Experts::Rows + Experts::Imbalance) * 64 + (Experts::KingRows + 192) * Experts::Safety);
}  // namespace astra63
