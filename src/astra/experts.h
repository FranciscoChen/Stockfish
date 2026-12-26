// SPDX-License-Identifier: GPL-3.0-or-later
// What can be named about a position, beside the piece interactions: space, material imbalance and, for each side, one
// sum of what it can do against the other and his king. All speak to the hidden layers of both heads.
#pragma once
#include "rim.h"
#include "rays.h"
#include "kernel.h"
#include "../../tools/net_record.h"
#include <array>
#include <cmath>
#include <cstring>

#ifndef SAFETY_LANES
#define SAFETY_LANES 256
#endif

namespace astra63 {
#ifndef BRIEF
#define BRIEF 0  // attacks feed the first half of the numbers
#endif
struct Experts {
    static constexpr int Lanes = 32, Safety = SAFETY_LANES, Brief = BRIEF ? Safety / 2 : Safety;
    static constexpr int SpaceRows = 2 * 3 * 4 * 24, Rows = SpaceRows, Imbalance = 2916;
    static constexpr int Offsets = 2 * 6 * 225, Squares = 64, Sliders = 3 * 2 * 4;
    // What a side can do, by row: a piece's reach, its stand, its lines to the king; a pawn; the king's room; all safe
    // moves; the mix of attackers; the colours of squares; whether a passed pawn survives and what it costs him; how many
    // problems he has at once.
    static constexpr int Pawns = 576, Room = Pawns + 240, Total = Room + 48, Mix = Total + 64, Colours = Mix + 128, Passers = Colours + 720, Burden = Passers + 720, Choice = Burden + 432,
                         // Rooks on open files; passed pawns together; pawns with a future and a shut in rook; how real a promotion is; safe checks.
                         Clear = Choice + 128, Pack = Clear + 18, Future = Pack + 570, Shut = Future + 54, Promise = Shut + 12, Checked = Promise + 320,
                         // What the board knows by itself: who attacks whom, pairs of pawns at most a file apart, where a piece could give check.
                         Pairs = Checked + 72, Checks = Pairs + 774, ActRows = Checks + 24,
                         ActAt = Offsets + Squares + Sliders, KingRows = ActAt + ActRows;

    char   magic[8];
    float  group[2][4][Lanes];             // the interactions of our army and of theirs, for a and for d
    int8_t row[Rows][2][Lanes];            // 1/128
    int8_t imbalance[Imbalance][2][Lanes];
    int8_t king[KingRows][Safety];         // 1/127
    int8_t attack[20 * 4 * 32][Brief];     // who attacks whom; a square and its mirror image share a row
    int8_t safety[2][3][Safety / 2][Lanes][2];  // 1/64, by expert, side (against their king, ours, both) and pairs of lanes

    bool valid() const {
        if (std::memcmp(magic, "EXPERTSC", 8)) return false;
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
    static int pair(const Stockfish::Net::Board& b, int c, int s, int t) {  // two pawns, seen by side c
        using namespace Stockfish; const auto id = [&](int z) { return 48 * !(b.by[c][PAWN] & Square(z)) + (z ^ (56 * c)) - 8; };
        return ActAt + Pairs + twins()[id(s)][id(t)];
    }
    static const std::array<std::array<int16_t, 96>, 96>& twins() {
        static const auto table = [] {  // a pair and its mirror image share a row
            std::array<std::array<int16_t, 96>, 96> x{}; int n = 0;
            for (int h = 1; h < 96; ++h) for (int l = 0; l < h; ++l) if (std::abs(h % 8 - l % 8) < 2) { const int H = std::max(h ^ 7, l ^ 7), L = std::min(h ^ 7, l ^ 7); x[h][l] = x[l][h] = H * H + L < h * h + l ? x[H][L] : int16_t(n++); }
            return x;
        }();
        return table;
    }
    template<int Sign> void pairs(int16_t* v, const Stockfish::Net::Board& b, int c, Stockfish::Bitboard changed) const {  // of the changed pawns with every pawn
        using namespace Stockfish; Bitboard rest = b.by[0][PAWN] | b.by[1][PAWN];
        for (auto m = changed; m;) { const Square s = pop_lsb(m); rest ^= s; for (auto t = rest & pawn_pair_bb(s); t;) move<Sign>(v, king[pair(b, c, s, pop_lsb(t))]); }
    }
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
        alignas(32) int16_t u[Safety]; t.store(u); pairs<1>(u, b, c, b.by[0][PAWN] | b.by[1][PAWN]); std::memcpy(v, u, sizeof u);
    }
    void advance(KingSums& s, const Stockfish::Net::Board& a, const Stockfish::Net::Board& b) const {
        using namespace Stockfish;
        for (int c : {0, 1}) {
            if (a.by[c][KING] != b.by[c][KING]) { rebuild(s[c], b, c); continue; }
            const Bitboard off = (a.by[0][PAWN] & ~b.by[0][PAWN]) | (a.by[1][PAWN] & ~b.by[1][PAWN]), on = (b.by[0][PAWN] & ~a.by[0][PAWN]) | (b.by[1][PAWN] & ~a.by[1][PAWN]);
            if (off) pairs<-1>(s[c], a, c, off); if (on) pairs<1>(s[c], b, c, on);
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
        Bitboard by[2][7]{}, all[2]{}, one[2]{}, two[2]{}, paired[2]{}, men[2]{}, men2[2]{};  // by type; covered at least once, twice, by two pawns; once and twice without the king
        Bitboard zone[2], jumps[2], seen[2][2], open[2][2]; // each king's zone, where knights, rooks and bishops hit it (through all, now)
        int      at[2]{}, checks[2]{};                     // against each king: the men that hit his zone, the queen's safe checks
        int      hold[2][2][2]{}, near[2][2][2]{};         // attacks of a side on the light and dark squares of a side's half and king's zone
        Bitboard sight[2][2];                              // lines and diagonals from each king on an empty board
        Bitboard times[2][4]{};                            // how often a side covers each square, one bit of the number a board: every pawn and piece, no king
        void add(int c, Bitboard x) { for (auto& t : times[c]) { const Bitboard y = t & x; t ^= x; x = y; } }
        int  covers(int c, int s) const { return int((times[c][0] >> s & 1) + (times[c][1] >> s & 1) * 2 + (times[c][2] >> s & 1) * 4 + (times[c][3] >> s & 1) * 8 - (paired[c] >> s & 1) + (by[c][Stockfish::KING] >> s & 1)); }  // two pawns count once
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
                for (int j = KNIGHT; j <= KING; ++j) for (auto m = (j == KING ? men[c] = one[c], men2[c] = two[c] : 0, b.by[c][j]); m && n[c] < 32;) {
                    const Square s = pop_lsb(m); const Bitboard r = attacks_bb(PieceType(j), s, b.occ);
                    piece[c][n[c]++] = {s, j, r}; by[c][j] |= r; two[c] |= one[c] & r; one[c] |= r;
                }
                all[c] = one[c];
                const auto& t = around[lsb(b.by[c][KING])]; zone[c] = t.zone; sight[c][0] = attacks_bb(ROOK, lsb(b.by[c][KING]), 0); sight[c][1] = attacks_bb(BISHOP, lsb(b.by[c][KING]), 0); jumps[c] = t.jumps; seen[c][0] = t.seen[0]; seen[c][1] = t.seen[1]; 
                const Rays lines(zone[c], b.occ); open[c][0] = lines.rook; open[c][1] = lines.bishop;
            }
            for (int c : {0, 1}) {
                const Square q = lsb(b.by[c][KING]); Bitboard safe = 0;
                for (int i = 0; i < n[c ^ 1]; ++i) {
                    const auto& x = piece[c ^ 1][i]; if (x.type == KING) continue; at[c] += bool(x.reach & zone[c]);
                    if (x.type == QUEEN) safe |= x.reach & ~b.all(c ^ 1) & ~all[c] & attacks_bb(QUEEN, q, b.occ ^ x.at);
                }
                checks[c] = popcount(safe);
            }
            constexpr Bitboard Dark = 0xAA55AA55AA55AA55ull;
            for (int c : {0, 1}) {
                add(c, by[c][PAWN]); add(c, paired[c]); for (int i = 0; i < n[c]; ++i) if (piece[c][i].type != KING) add(c, piece[c][i].reach);
                for (int k : {0, 1}) for (int bit = 0; bit < 4; ++bit) {
                    const Bitboard f = times[c][bit] & (k == WHITE ? 0xFFFFFFFFull : 0xFFFFFFFF00000000ull), z = times[c][bit] & zone[k]; const int fd = popcount(f & Dark), zd = popcount(z & Dark);
                    hold[c][k][1] += fd << bit; hold[c][k][0] += (popcount(f) - fd) << bit; near[c][k][1] += zd << bit; near[c][k][0] += (popcount(z) - zd) << bit;
                }
            }
        }
    };
    static int reach(const Stockfish::Net::Board& b, const Sight& v, int d, int at, Stockfish::Bitboard gone = 0) {  // men of side d that reach a square, also once a man is gone
        using namespace Stockfish; int n = v.covers(d, at);
        if (v.one[d] & gone) for (int i = 0; i < v.n[d]; ++i) {
            const auto& x = v.piece[d][i]; if (x.type < BISHOP || x.type == KING || !(x.reach & gone) || (x.reach & Square(at))) continue;
            n += bool(Attacks::attacks_bb(PieceType(x.type), x.at, b.occ ^ gone) & Square(at));
        }
        return n;
    }
    // The rest of what side o can do: roles, passed pawns, trapped men, promotions and checks.
    template<class F> static void more(const Stockfish::Net::Board& b, const Sight& v, int c, int stage, Stockfish::Bitboard passed, F add) {
        using namespace Stockfish; using namespace Stockfish::Attacks;
        constexpr Bitboard A = 0x0101010101010101ull;
        const auto hits = [](int k, Bitboard z) { return k == WHITE ? pawn_attacks_bb<WHITE>(z) : pawn_attacks_bb<BLACK>(z); };
        const auto apart = [](int y, int z) { return std::max(std::abs(y % 8 - z % 8), std::abs(y / 8 - z / 8)); };
        const int o = c ^ 1; const Square q = lsb(b.by[c][KING]), k = lsb(b.by[o][KING]); const auto &t = v.by[c], &u = v.by[o]; const bool turn = b.stm == c;
        const Bitboard foe = b.all(o), own = b.all(c), P = b.by[c][PAWN], Q = b.by[o][PAWN], zone = v.zone[c], theirs = P & ~fill((c == WHITE ? Q >> 8 : Q << 8) | hits(o, Q), o);
        const auto far = [](int d, Bitboard z) -> Bitboard { return z & (d == WHITE ? ~0xFFFFFFull : 0xFFFFFFFFFFull); };
        // Passed pawns: the two furthest and how they stand, the kings around them, whether they can go on.
        const auto rank = [](int d, int z) { return (z ^ (56 * d)) / 8; };
        int best[2] = {-1, -1}, his = -1;
        for (auto m = passed; m;) { const int z = pop_lsb(m); if (best[0] < 0 || rank(o, z) > rank(o, best[0])) best[1] = best[0], best[0] = z; else if (best[1] < 0 || rank(o, z) > rank(o, best[1])) best[1] = z; }
        for (auto m = theirs; m;) { const int z = pop_lsb(m); if (his < 0 || rank(c, z) > rank(c, his)) his = z; }
        if (best[0] >= 0) {
            const auto level = [&](int z) { return std::max(0, rank(o, z) - 3); };
            const int gap = best[1] < 0 ? 0 : std::abs(best[0] % 8 - best[1] % 8), holds = b.by[c][QUEEN] ? 3 : b.by[c][ROOK] ? 2 : bool(b.by[c][KNIGHT] | b.by[c][BISHOP]);
            add(Pack + (((level(best[0]) * 5 + (best[1] < 0 ? 4 : level(best[1]))) * 3 + (gap < 2 ? 0 : gap < 3 ? 1 : 2)) * 2 + (popcount(passed) > 2)) * 4 + holds);
        }
        if (stage < 2) {
            const auto near = [](int d) { return d < 2 ? 0 : std::min(3, d - 1); }; int prey = 9; for (auto m = P; m;) prey = std::min(prey, apart(k, pop_lsb(m)));
            add(Pack + 480 + (stage * 5 + (best[0] < 0 ? 4 : near(apart(k, best[0])))) * 4 + (best[0] < 0 ? 0 : near(apart(q, best[0]))));
            add(Pack + 520 + (stage * 5 + (his < 0 ? 4 : near(apart(k, his)))) * 5 + (prey > 8 ? 4 : near(prey)));
        }
        int goes[2]{}, held[2]{};  // ours, his
        for (int d : {0, 1}) {
            const int w = d ? c : o;
            for (auto m = d ? theirs : passed; m;) {
                const int s = pop_lsb(m), y = s + (w == WHITE ? 8 : -8); if (b.occ & Square(y)) { held[d] = std::max(held[d], 1); continue; }
                if (reach(b, v, w, y, square_bb(Square(s))) >= reach(b, v, w ^ 1, y)) ++goes[d]; else held[d] = 2;
            }
        }
        add(Future + ((std::min(2, goes[0]) * 3 + held[0]) * 3 + std::min(2, goes[1])) * 2 + turn);
        if (rank(c, q) == 0) {
            const Bitboard second = 0xFFull << (c ? 48 : 8), R = b.by[c][ROOK] & (0xFFull << (56 * c)); const bool in = R & (q % 8 > 3 ? ~((2ull << q) - 1) : (1ull << q) - 1);
            const int state = b.by[o][ROOK] & second ? 2 : bool(u[ROOK] & second & ~foe & ~v.all[c]); add(Shut + (state * 2 + in) * 2 + turn);
        }
        int count = 0;
        for (auto m = far(o, passed); m && count < 4; ++count) {  // how real is the promotion?
            const int z = pop_lsb(m), up = o ? -8 : 8, y = z + up; bool path = true, next = false;
            for (int w = y; w >= 0 && w < 64 && path; w += up) { const int foes = v.all[c] & Square(w) ? reach(b, v, c, w) : 0; path = !(b.occ & Square(w)) && (!foes || reach(b, v, o, w, square_bb(Square(z))) >= foes); next |= path; }
            const int state = path ? 0 : b.occ & Square(y) ? foe & Square(y) ? 2 : 3 : next ? 1 : 4;
            add(Promise + (((rank(o, z) - 3) * 5 + state) * 4 + std::min(3, v.at[o])) * 4 + (v.at[c] > 1) * 2 + (v.checks[o] > 0));
        }
        add(Checked + (((std::min(2, rank(c, q)) * 3 + std::min(2, v.checks[c])) * 2 + bool(zone & ~foe & ~square_bb(q) & v.men2[o] & ~v.men[c])) * 2 + turn) * 2 + (stage < 2));
    }
    // What side o can do against side c and his king.
    template<class F> static void act(const Stockfish::Net::Board& b, const Sight& v, int c, int stage, F add) {
        using namespace Stockfish; using namespace Stockfish::Attacks;
        constexpr Bitboard A = 0x0101010101010101ull, H = A << 7, Dark = 0xAA55AA55AA55AA55ull;
        const auto hits = [](int k, Bitboard z) { return k == WHITE ? pawn_attacks_bb<WHITE>(z) : pawn_attacks_bb<BLACK>(z); };
        const auto ahead = [](int d, Bitboard z) { return d == WHITE ? z << 8 : z >> 8; };
        const int o = c ^ 1; const Square q = lsb(b.by[c][KING]), k = lsb(b.by[o][KING]); const auto &t = v.by[c], &u = v.by[o];
        const Bitboard zone = v.zone[c], foe = b.all(o), own = b.all(c), P = b.by[c][PAWN], Q = b.by[o][PAWN], far = c == WHITE ? 0xFFFFFFFFull : 0xFFFFFFFF00000000ull;
        const Bitboard minor = t[PAWN] | t[KNIGHT] | t[BISHOP], bad[7] = {0, 0, t[PAWN], t[PAWN], minor, minor | t[ROOK], v.all[c]}, jumps = v.jumps[c];
        const auto &seen = v.seen[c], &open = v.open[c];
        const Bitboard duty = foe & ~b.by[o][KING] & v.all[c] & v.one[o] & ~v.two[o]; Bitboard pinned = 0;
        for (auto m = (attacks_bb(ROOK, k, 0) & (b.by[c][ROOK] | b.by[c][QUEEN])) | (attacks_bb(BISHOP, k, 0) & (b.by[c][BISHOP] | b.by[c][QUEEN])); m;) {
            const Bitboard line = between_bb(pop_lsb(m), k) & b.occ & ~b.by[o][KING]; if (line && !more_than_one(line)) pinned |= line & foe;
        }
        int clear = 0, shut = 0;
        const Bitboard near[6] = {0, 0, jumps, open[1], open[0], open[0] | open[1]}, wide[6] = {0, 0, 0, seen[1], seen[0], seen[0] | seen[1]}, leap = jumps & ~t[PAWN];
        int total = 0, kinds = bool(Q & (zone | (o == WHITE ? zone >> 8 | zone >> 16 : zone << 8 | zone << 16)));
        for (int i = 0; i < v.n[o]; ++i) {
            const auto& x = v.piece[o][i]; const int j = x.type; if (j == KING) continue;
            const Square s = x.at; const Bitboard r = x.reach, go = r & ~foe & ~bad[j];
            const bool now = r & zone, one = go & near[j], two = j == KNIGHT ? bool((r | Area::leaps(go)) & leap) : bool((go | s) & wide[j]);
            const int d = now ? 0 : one ? 1 : 3 - two;  // moves to the king's zone
            const int moves = popcount(go), held = pinned & s ? 2 : bool(r & duty), over = popcount(go & far); total += held ? 0 : moves; kinds |= int(d < 2) << (j - 1);
            add((((j - KNIGHT) * 4 + d) * 4 + int(moves > 1) + (moves > 4) + (moves > 8)) * 9 + held * 3 + int(over > 0) + (over > 3));
            if (j == ROOK) if (const Bitboard file = zone & (A << (s % 8))) {  // a file into the king's zone without a pawn of his own in the way
                const Bitboard up = file & ~((2ull << s) - 1), down = file & ((1ull << s) - 1); bool free = false;
                if (up) { const Square z = lsb(up); free |= !(between_bb(s, z) & Q & ~square_bb(z)); }
                if (down) { const Square z = msb(down); free |= !(between_bb(s, z) & Q & ~square_bb(z)); }
                if (free) (fill(ahead(o, square_bb(s)), o) & P ? shut : clear)++;
            }
        }
        const auto back = [&](Bitboard z) { return ahead(c, z); };  // the squares one step behind, for his pawns
        const Bitboard faced = back(P), stuck = back(b.occ), sound = back((~t[PAWN] & (~v.all[c] | v.all[o])) | (t[PAWN] & u[PAWN])), meets = back(hits(c, P));
        static constexpr uint8_t state[16] = {2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0, 4, 0, 1, 0};
        for (auto m = Q; m;) {
            const Square s = pop_lsb(m); const int is = (faced >> s & 1) | (stuck >> s & 1) * 2 | (sound >> s & 1) * 4 | (meets >> s & 1) * 8;
            add(Pawns + ((std::min(3, std::abs(s % 8 - q % 8)) * 6 + (s ^ (56 * o)) / 8 - 1) * 5 + state[is]) * 2 + (u[PAWN] >> s & 1));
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
        int close = 0; for (int j = KNIGHT; j <= QUEEN; ++j) close += bool(u[j] & zone);
        add(Choice + (((std::min(3, popcount(loose)) * 2 + (close > 1 && b.by[o][QUEEN])) * 2 + bool(passed & far)) * 2 + (b.stm == c)) * 4 + stage);
        for (int dark : {0, 1}) {
            const Bitboard shade = dark ? Dark : ~Dark; const int d = v.hold[o][c][dark] - v.hold[c][c][dark], z = v.near[o][c][dark] - v.near[c][c][dark], pawns = popcount(P & shade);
            add(Colours + (((bool(b.by[c][BISHOP] & shade) * 2 + bool(b.by[o][BISHOP] & shade)) * 2 + bool(shade & q)) * 3 + (pawns < 2 ? 0 : pawns < 4 ? 1 : 2)) * 30
                + (d < -8 ? 0 : d < -3 ? 1 : d < 1 ? 2 : d < 5 ? 3 : d < 10 ? 4 : 5) * 5 + (z < -3 ? 0 : z < 0 ? 1 : z < 2 ? 2 : z < 5 ? 3 : 4));
        }
        add(Clear + (std::min(2, clear) * 3 + std::min(2, shut)) * 2 + bool(b.by[o][QUEEN]));
        more(b, v, c, stage, passed, add);
        add(Total + std::min(63, total)); add(Mix + kinds * 4 + std::min(3, popcount((zone | (c == WHITE ? zone << 8 : zone >> 8)) & own & ~b.by[c][KING] & ~P)));
    }
    // What needs no working out: who attacks whom, for both sides at once, and where each kind of piece could give check.
    template<class F, class G> static void known(const Stockfish::Net::Board& b, const Sight& v, F add, G hits) {
        using namespace Stockfish; using namespace Stockfish::Attacks;
        // Pawns hit knights and rooks; knights and queens any man; bishops and rooks any but queens.
        static constexpr int8_t kind[6][6] = {{}, {0, 0, 0, 0, 1, 0}, {0, 2, 3, 4, 5, 6}, {0, 7, 8, 9, 10, 0}, {0, 11, 12, 13, 14, 0}, {0, 15, 16, 17, 18, 19}};
        const auto both = [&](int j) { return b.by[0][j] | b.by[1][j]; };
        const Bitboard P = both(PAWN), N = both(KNIGHT), B = both(BISHOP), R = both(ROOK), Q = both(QUEEN), one = P | B | Q, two = N | B, four = R | Q, white = b.all(WHITE), most = P | N | B | R, black = b.all(BLACK);
        static constexpr int8_t fold[8] = {0, 1, 2, 3, 3, 2, 1, 0};
        const auto hit = [&](int side, int j, Bitboard t) {
            while (t) {
                const int z = pop_lsb(t), type = int(one >> z & 1) + int(two >> z & 1) * 2 + int(four >> z & 1) * 4, own = !(white >> z & 1), at = kind[j][type] * 128 + fold[z & 7], row = z >> 3;
                hits(0, at + (!side * 2 + !own) * 32 + row * 4); hits(1, at + (side * 2 + own) * 32 + (7 - row) * 4);
            }
        };
        constexpr Bitboard A = 0x0101010101010101ull, H = A << 7;
        for (int side : {0, 1}) {
            const Bitboard p = b.by[side][PAWN], left = side == WHITE ? (p & ~A) << 7 : (p & ~A) >> 9, right = side == WHITE ? (p & ~H) << 9 : (p & ~H) >> 7;
            hit(side, PAWN, left & (N | R)); hit(side, PAWN, right & (N | R));
            for (int i = 0; i < v.n[side]; ++i) if (const auto& x = v.piece[side][i]; x.type != KING) hit(side, x.type, x.reach & (x.type == KNIGHT || x.type == QUEEN ? most | Q : most));
        }
        for (int c : {0, 1}) {
            const int o = 1 - c, me = b.stm == c; const Square q = lsb(b.by[c][KING]); const auto [slant, straight] = both_attacks_bb(q, b.occ);
            const Bitboard from[4] = {attacks_bb(KNIGHT, q), slant, straight, slant | straight}, foe = c ? white : black;
            for (int j = 0; j < 4; ++j) { const Bitboard y = v.by[o][j + KNIGHT] & from[j] & ~foe; add(c, Checks + (j * 3 + (!y ? 0 : y & ~v.all[c] ? 2 : 1)) * 2 + me); }
        }
    }
    // Everything the experts add to the hidden layers of contacts and race.
    // Rows to add, fetched while the next facts are worked out and then summed in registers.
    struct Rowlist {
        const int8_t* row[256]; int n = 0;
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
    void eval(const Stockfish::Net::Board& b, const KingSums& sums, float (&h)[2][Lanes]) const { eval(b, sums, h, Sight(b)); }
    void eval(const Stockfish::Net::Board& b, const KingSums& sums, float (&h)[2][Lanes], const Sight& sight) const {
        using namespace Stockfish;
        const int us = b.stm; Rowlist rows, aims[2];
        Rowlist hits[2]; known(b, sight, [&](int c, int i) { aims[us ^ c ^ 1].add(king[ActAt + i]); }, [&](int c, int i) { hits[us ^ c ^ 1].add(attack[i]); });
        const Bitboard pawns[2] = {sight.by[WHITE][PAWN], sight.by[BLACK][PAWN]};
        const int left = popcount(b.occ & ~(b.by[0][PAWN] | b.by[1][PAWN])) - 2, stage = left <= 2 ? 0 : left <= 6 ? 1 : left <= 10 ? 2 : 3;
        rows.add(imbalance[b.imbalance(us)][0]);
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
        for (int p : {0, 1}) { std::memcpy(u[p], sums[us ^ p ^ 1], sizeof u[p]); aims[p].sum<Safety>(u[p]); hits[p].sum<Brief>(u[p]); }
#if defined(__AVX2__)
        const auto clip = [](const int16_t* x) { return _mm256_min_epi16(_mm256_set1_epi16(127), _mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(x)), _mm256_setzero_si256())); };
        for (int i = 0; i < Safety; i += 16) {
            const auto x = clip(u[0] + i), y = clip(u[1] + i);
            _mm256_store_si256(reinterpret_cast<__m256i*>(u[0] + i), _mm256_mullo_epi16(x, x));
            _mm256_store_si256(reinterpret_cast<__m256i*>(u[1] + i), _mm256_mullo_epi16(y, y));
            _mm256_store_si256(reinterpret_cast<__m256i*>(u[2] + i), _mm256_mullo_epi16(x, y));
        }
        uint16_t at[3 * Safety / 2]; int live = 0; for (int i = 0; i < 3 * Safety / 2; i += 8) {
            unsigned m = ~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(&u[0][0] + 2 * i)), _mm256_setzero_si256()))) & 255u;
            for (; m; m &= m - 1) at[live++] = uint16_t(i + __builtin_ctz(m));
        }
#else
        for (int i = 0; i < Safety; ++i) { const int x = std::clamp<int>(u[0][i], 0, 127), y = std::clamp<int>(u[1][i], 0, 127); u[0][i] = int16_t(x * x); u[1][i] = int16_t(y * y); u[2][i] = int16_t(x * y); }
#endif
        for (int e : {0, 1}) {
            alignas(32) int32_t total[Lanes];
#if defined(__AVX2__)
            // More than half the pairs are zero: only the others are multiplied.
            __m256i r0 = _mm256_setzero_si256(), r1 = r0, r2 = r0, r3 = r0; const int8_t* const table = &safety[e][0][0][0][0];
            for (int i = 0; i < live; ++i) {
                const int8_t* x = table + 2 * Lanes * at[i]; int32_t pair; std::memcpy(&pair, &u[0][0] + 2 * at[i], 4); const auto two = _mm256_set1_epi32(pair);
                r0 = _mm256_add_epi32(r0, _mm256_madd_epi16(two, wide(x))); r1 = _mm256_add_epi32(r1, _mm256_madd_epi16(two, wide(x + 16)));
                r2 = _mm256_add_epi32(r2, _mm256_madd_epi16(two, wide(x + 32))); r3 = _mm256_add_epi32(r3, _mm256_madd_epi16(two, wide(x + 48)));
            }
            auto* to = reinterpret_cast<__m256i*>(total); _mm256_store_si256(to, r0); _mm256_store_si256(to + 1, r1); _mm256_store_si256(to + 2, r2); _mm256_store_si256(to + 3, r3);
#else
            std::fill_n(total, Lanes, 0);
            for (int p : {0, 1, 2}) for (int i = 0; i < Safety; ++i) for (int j = 0; j < Lanes; ++j) total[j] += u[p][i] * safety[e][p][i / 2][j][i & 1];
#endif
            for (int j = 0; j < Lanes; ++j) h[e][j] = v[32 * e + j] * (1.f / 128) + total[j] * (1.f / (16129 * 64));
        }
    }
};
static_assert(sizeof(Experts) == 8 + 1024 + (Experts::Rows + Experts::Imbalance) * 64 + (Experts::KingRows + 192) * Experts::Safety + 2560 * Experts::Brief);
}  // namespace astra63
