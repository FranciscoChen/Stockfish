// SPDX-License-Identifier: GPL-3.0-or-later
#include "astra/move_policy.h"
#include "policy_weights.h"
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <type_traits>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace astra63 {

MovePolicy::Features::Features(const Position& p) :
    pos(p), table(p), us(p.side_to_move()), king(p.square<KING>(~us)),
    attacked(p.threats_by(ALL_PIECES)),
    minor(p.threats_by(KNIGHT) | p.threats_by(BISHOP)), pawns(p.threats_by(PAWN)),
    major(p.pieces(~us, ROOK, QUEEN)),
    cover(us == WHITE ? pawn_attacks_bb<WHITE>(p.pieces(us, PAWN))
                      : pawn_attacks_bb<BLACK>(p.pieces(us, PAWN))) {
    Bitboard once[2]{}, two[2]{}, light[2]{}, rook[2]{};
    for (Color c : {us, ~us})
    {
        constexpr Bitboard A = 0x0101010101010101ull, H = A << 7;
        const Bitboard P = p.pieces(c, PAWN), l = c == WHITE ? (P & ~A) << 7 : (P & ~A) >> 9, r = c == WHITE ? (P & ~H) << 9 : (P & ~H) >> 7;
        const int k = c != us;
        once[k] = l | r, two[k] = l & r;
        for (Bitboard b = p.pieces(c) & ~P; b;)
        {
            const Square s = pop_lsb(b);
            const PieceType x = type_of(p.piece_on(s));
            const Bitboard a = Attacks::attacks_bb(x, s, p.pieces());
            two[k] |= once[k] & a, once[k] |= a;
            if (x == KNIGHT || x == BISHOP) light[k] |= a;
            if (x == ROOK) rook[k] |= a;
        }
    }
    const auto risky = [&](int k, Color c, Bitboard mine, Bitboard his) {  // men of c that can be taken with profit
        return p.pieces(c) & ~p.pieces(KING) & ((once[1-k] & ~once[k]) | (two[1-k] & ~two[k] & ~mine) | (his & ~p.pieces(PAWN))
                 | (light[1-k] & p.pieces(ROOK, QUEEN)) | (rook[1-k] & p.pieces(QUEEN)));
    };
    twice = two[1];
    danger = risky(0, us, cover, pawns), loose = risky(1, ~us, pawns, cover);
    // What matters to a side: men no pawn holds, the other king's zone, the square before a passed pawn. And where pawns can come to attack it.
    const auto fill = [](Bitboard x, Color c) {
        if (c == WHITE) { x |= x << 8; x |= x << 16; x |= x << 32; } else { x |= x >> 8; x |= x >> 16; x |= x >> 32; }
        return x;
    };
    Bitboard stops = 0;
    for (Color c : {us, ~us})
    {
        const Bitboard front = fill(p.pieces(~c, PAWN), ~c);
        chase[c != us] = ~c == WHITE ? pawn_attacks_bb<WHITE>(front) : pawn_attacks_bb<BLACK>(front);
        const Bitboard passed = p.pieces(c, PAWN) & ~(front | chase[c != us]) & (c == WHITE ? ~0xFFFFFFull : 0xFFFFFFFFFFull);
        stops |= c == WHITE ? passed << 8 : passed >> 8;
    }
    for (int k : {0, 1})
    {
        const Color o = k ? us : ~us;
        goal[k] = (p.pieces(o) & ~(k ? cover : pawns)) | Attacks::attacks_bb(KING, p.square<KING>(o)) | p.square<KING>(o) | stops;
    }
    slid = ray[0] = ray[1] = 0;
    for (Color c : {us, ~us})
    {
        const Square k = p.square<KING>(~c);
        const Bitboard box = Attacks::attacks_bb(KING, k) | k;
        if (c == us) zone = box;
        for (Bitboard b = p.pieces(c, BISHOP) | p.pieces(c, ROOK, QUEEN); b;)
        {
            const Square s = pop_lsb(b);
            const PieceType x = type_of(p.piece_on(s));
            if (c == us) slid |= Attacks::attacks_bb(x, s, p.pieces());
            for (Bitboard h = Attacks::attacks_bb(x, s, 0) & box; h;)
                ray[c != us] |= Attacks::between_bb(s, pop_lsb(h)) & ~square_bb(s);
        }
    }
    alone = danger & ~once[0], soft = p.pieces(~us) & ~once[1];
}

int MovePolicy::Features::exposure(Square sq) const {
    return (pawns & sq) ? 3 : (minor & sq) ? 2 : int(bool(attacked & sq));
}

MovePolicy::Action MovePolicy::Features::operator()(Move m) const {
    const bool castle = m.type_of() == CASTLING, promo = m.type_of() == PROMOTION;
    const bool ep = m.type_of() == EN_PASSANT, shortSide = m.to_sq() > m.from_sq();
    const Square from = m.from_sq();
    const Square to = castle ? relative_square(us, shortSide ? SQ_G1 : SQ_C1) : m.to_sq();
    const PieceType mover = type_of(pos.moved_piece(m));
    const PieceType land = promo ? m.promotion_type() : mover;
    const int p = mover - PAWN, t = land - PAWN;
    const int victim = castle ? 0 : ep ? int(PAWN) : int(type_of(pos.piece_on(to)));
    const bool check = pos.gives_check(m);
    int prior = 0;
    for (int i : table.indices(m, check))
        prior += PolicyWeights[i];

    // A vacated source can open an attack on the landing square. SEE only
    // needs to run if one of the two squares is on an enemy attack.
    const bool losing = m.type_of() == NORMAL && mover != KING
                     && (attacked & (from | to)) && !pos.see_ge(m);
    // Inspect the landing piece's threats with the source and EP victim
    // removed. These are geometric targets. No Position copy or make/unmake.
    Bitboard targets = 0;
    int gain = 5, trade = 0, saved = 0, made = 0, role = 0, bare = 0;
    // Activity: the squares a piece can go to, its pressure on the other king's zone and the pieces it attacks.
    const auto active = [&](PieceType x, Bitboard reach, Color side) {
        const Square k = pos.square<KING>(~side);
        return x == PAWN ? 0 : popcount(reach & ~pos.pieces(side)) + 2 * popcount(reach & (Attacks::attacks_bb(KING, k) | k))
                               + 2 * popcount(reach & pos.pieces(~side) & ~pos.pieces(PAWN, KING));
    };
    const auto grade = [](int n) { return n < 2 ? 0 : n < 5 ? 1 : n < 8 ? 2 : n < 12 ? 3 : 4; };
    if (!castle)
    {
        Bitboard occ = pos.pieces() ^ from;
        if (ep)
            occ ^= make_square(file_of(to), rank_of(from));
        const Bitboard reach = land == PAWN ? Attacks::attacks_bb(PAWN, to, us)
                             : land == KING || land == KNIGHT ? Attacks::attacks_bb(land, to)
                             : Attacks::attacks_bb(land, to, occ);
        targets = reach & occ & pos.pieces(~us) & ~pos.pieces(KING);
        // Problems: what the move takes out of danger (itself, a man it now guards, or by removing the attacker) and what it newly endangers.
        if (!losing)
        {
            Bitboard safe = (danger & from) | (danger & ~from & alone & reach);
            if (victim && !ep)
                safe |= danger & ~twice & (victim == PAWN ? Attacks::attacks_bb(PAWN, to, ~us) : Attacks::attacks_bb(PieceType(victim), to, pos.pieces()));
            const Bitboard above = land == PAWN ? ~pos.pieces(PAWN) : land == KNIGHT || land == BISHOP ? major : land == ROOK ? pos.pieces(QUEEN) : 0;
            saved = std::min(2, popcount(safe)), made = std::min(2, popcount(targets & ~loose & (soft | above)));
        }
        if (slid & from)  // what a slider behind the moving man now sees
        {
            const Bitboard after = occ | to;
            for (Bitboard b = (pos.pieces(us, BISHOP) | pos.pieces(us, ROOK, QUEEN)) & ~square_bb(from); b;)
            {
                const Square s = pop_lsb(b);
                const PieceType x = type_of(pos.piece_on(s));
                const Bitboard now = Attacks::attacks_bb(x, s, pos.pieces());
                if (!(now & from)) continue;
                const Bitboard more = Attacks::attacks_bb(x, s, after) & ~now & ~square_bb(to);
                bare |= bool(more & zone) + 2 * bool(more & pos.pieces(~us) & (soft | loose | (x == QUEEN ? 0 : pos.pieces(QUEEN)) | (x == BISHOP ? major : 0)));
            }
        }
        // The role of a piece: whether it touches something that matters, and whether no pawn can ever drive it away in the other half.
        const auto part = [&](int k, Square s, Bitboard hits) {
            const Bitboard far = (k ? ~us : us) == WHITE ? 0xFFFFFFFF00000000ull : 0xFFFFFFFFull;
            return 2 * bool(far & ~chase[k] & s) + bool(hits & goal[k] & ~square_bb(s));
        };
        if (victim > PAWN)
        {
            const Bitboard now = mover == PAWN || mover == KING ? 0 : Attacks::attacks_bb(mover, from, pos.pieces());
            const bool idle = mover != PAWN && mover != KING && !(now & goal[0] & ~square_bb(to)) && popcount(now & ~pos.pieces(us) & ~attacked) < 3;
            role = 1 + 128 + (((victim - KNIGHT) * 4 + part(1, to, Attacks::attacks_bb(PieceType(victim), to, pos.pieces()))) * 5 + std::min(int(mover), 5) - 1) * 4 + idle * 2 + losing;
        }
        else if (land >= KNIGHT && land <= QUEEN && !promo)
            role = 1 + (((land - KNIGHT) * 4 + part(0, from, Attacks::attacks_bb(mover, from, pos.pieces()))) * 4 + part(0, to, reach)) * 2 + bool(cover & to);
        const int before = mover == PAWN ? 0 : active(mover, Attacks::attacks_bb(mover, from, pos.pieces()), us);
        if (land != PAWN)
        {
            const int d = active(land, reach & ~square_bb(from), us) + bool(reach & from) - before;
            gain = d <= -7 ? 0 : d <= -4 ? 1 : d <= -2 ? 2 : d == -1 ? 3 : d == 0 ? 4 : d == 1 ? 6 : d <= 3 ? 7 : d <= 5 ? 8 : d <= 8 ? 9 : 10;
        }
        if (victim)
            trade = 1 + ((victim - 1) * 5 + (ep ? 0 : victim == PAWN ? 0 : grade(active(PieceType(victim), Attacks::attacks_bb(PieceType(victim), to, pos.pieces()), ~us)))) * 5 + grade(before);
    }
    const int prize = (targets & major) ? ((targets & pos.pieces(QUEEN)) ? 5 : 4)
                    : (targets & pos.pieces(BISHOP, KNIGHT)) ? 3
                    : targets ? ((targets & pawns) ? 1 : 2) : 0;
    const int dx = std::abs(int(file_of(king)) - int(file_of(to)));
    const int dy = std::abs(int(rank_of(king)) - int(rank_of(to)));
    const int line = !dx || !dy ? 1 : dx == dy ? 2 : 0;
    const int special = ep ? 1 : castle ? 2 + !shortSide : promo ? 4 + m.promotion_type() - KNIGHT : 0;

    return {int16_t(prior), {
        uint16_t(((p * 6 + victim) * 2 + check) * 2 + losing),
        uint16_t(Escape + ((p * 4 + exposure(from)) * 4 + exposure(to)) * 2 + bool(cover & to)),
        uint16_t(Threat + ((t * 6 + prize) * 2 + more_than_one(targets)) * 2 + losing),
        uint16_t(King + (t * 8 + std::max(dx,dy)) * 3 + line),
        uint16_t(SquareTo + t * 64 + relative_square(us,to)),
        uint16_t(SquareFrom + p * 64 + relative_square(us,from)),
        uint16_t(Special + special),
        uint16_t(Gain + p * 11 + gain),
        uint16_t(Trade + trade),
        uint16_t(Problems + ((std::min(3, popcount(danger)) * 3 + saved) * 3 + made) * 2 + losing),
        uint16_t(Role + role),
        uint16_t(Line + ((p * 4 + bool(ray[0] & from) + 2 * bool(ray[0] & to)) * 4 + bool(ray[1] & from) + 2 * bool(ray[1] & to)) * 4 + bare)
    }};
}

void MovePolicy::copy_encoder(const PairWeights& pair) {
    for (int e : {0, 1})
    {
        const auto& src = e ? pair.race.core : pair.contact.core;
        std::memcpy(encoder[e].piece, src.piece, sizeof src.piece);
        std::memcpy(encoder[e].opponent, src.opponent, sizeof src.opponent);
    }
}

bool MovePolicy::shares(const PairWeights& pair) const {
    return !std::memcmp(encoder[0].piece, pair.contact.core.piece, sizeof encoder[0].piece)
        && !std::memcmp(encoder[1].piece, pair.race.core.piece, sizeof encoder[1].piece);
}

void MovePolicy::inputs(const Position& pos, const PairState* shared, Input& x) const {
    const Color us = pos.side_to_move();
    for (int e : {0, 1})
    {
        alignas(32) int16_t h[2][Width];
        for (int r : {0, 1})
        {
            const Color c = Color(us ^ r);
            auto& v = h[r];
            if (shared)
                std::memcpy(v, shared->s[e].army[c], sizeof v);
            else
            {
                std::fill_n(v, Width, 0);
                for (Bitboard pieces = pos.pieces(c); pieces;)
                {
                    const Square s = pop_lsb(pieces);
                    const int index = 64 * (type_of(pos.piece_on(s)) - PAWN) + relative_square(c,s);
                    const auto& row = encoder[e].piece[index];
                    for (int j = 0; j < Width; ++j)
                        v[j] += row[j];
                }
            }
            const auto& row = encoder[e].opponent[relative_square(c, pos.square<KING>(~c))];
            for (int j = 0; j < Width; ++j)
                v[j] = int16_t(std::clamp(v[j] + row[j], 0, 127));
        }
        for (int b = 0; b < 4; ++b)
            for (int j = 0; j < crossed::N; ++j)
                x[(4*e + b)*crossed::N + j] = int16_t(h[b/2][j] * h[b%2][j + crossed::N]);
    }
    auto* a = x.data() + Products;
    std::fill_n(a, 31, 0);
    a[popcount(pos.pieces()) - 2] = 16129;
    a[31] = int16_t((std::min(pos.rule50_count(), 99)*16129 + 49)/99);
    a[32] = 16129 * bool(pos.checkers());
    for (int i = 0; i < 4; ++i)
        a[33+i] = 16129 * bool(pos.can_castle(CastlingRights(1 << (i ^ (2*us)))));
    a[37] = 16129 * (pos.ep_square() != SQ_NONE);
}

static int project_policy(const int16_t* x, const int8_t* w) {
    int total = 0, j = 0;
#if defined(__AVX2__)
    __m256i acc = _mm256_setzero_si256();
    for (; j+16 <= MovePolicy::Inputs; j += 16)
    {
        const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+j));
        const auto u = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w+j));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(v, _mm256_cvtepi8_epi16(u)));
    }
    auto sum = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc,1));
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum,8));
    total = _mm_cvtsi128_si32(_mm_add_epi32(sum, _mm_srli_si128(sum,4)));
#endif
    // 934 * 16129 * 128 fits in a signed 32-bit accumulator.
    for (; j < MovePolicy::Inputs; ++j)
        total += x[j] * w[j];
    return total;
}

void MovePolicy::logits(const Position& pos, const PairState* shared,
                        const Move* moves, int n, float* out) const {
    if (n <= 1)
    {
        if (n == 1) out[0] = 0;
        return;
    }
    Input x;
    inputs(pos, shared, x);
    alignas(32) float q[Lanes];
    for (int k = 0; k < Lanes; ++k)
    {
        const float u = project_policy(x.data(),head.weight[k]) * (head.scale[k]/16129.f) + head.offset[k];
        q[k] = k < Rank ? (u / (1 + std::abs(u))) * head.keyScale[k] : u;
    }
    const Features features(pos);
    for (int i = 0; i < n; ++i)
    {
        const Action m = features(moves[i]);
        int bias = 0;
        for (int r : m.index) bias += head.bias[r];
        float z = head.gain * (m.table / 32.f) + bias / 256.f;
#if defined(__AVX2__)
        static_assert(Rank == 8 && Hidden == 32 && Terms == 12);
        __m128i low = _mm_setzero_si128();
        __m256i high[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()};
        for (int r : m.index)
        {
            const auto* k = reinterpret_cast<const __m128i*>(head.key[r]);
            low = _mm_add_epi16(low, _mm_cvtepi8_epi16(_mm_loadl_epi64(k)));
            for (int j : {0, 1})
                high[j] = _mm256_add_epi16(high[j], _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(head.key[r] + Rank + 16*j))));
        }
        const auto real = [](__m128i v) { return _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v)); };
        __m256 total = _mm256_mul_ps(real(low), _mm256_load_ps(q));
        for (int j = 0; j < 4; ++j)
        {
            const auto part = j & 1 ? _mm256_extracti128_si256(high[j/2],1) : _mm256_castsi256_si128(high[j/2]);
            const auto h = _mm256_min_ps(_mm256_set1_ps(1), _mm256_max_ps(_mm256_setzero_ps(),
                _mm256_add_ps(_mm256_mul_ps(real(part), _mm256_loadu_ps(head.keyScale + Rank + 8*j)), _mm256_load_ps(q + Rank + 8*j))));
            total = _mm256_add_ps(total, _mm256_mul_ps(_mm256_mul_ps(h, h), _mm256_loadu_ps(head.out + 8*j)));
        }
        const __m128 half = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total,1));
        const __m128 two = _mm_add_ps(half, _mm_movehl_ps(half, half));
        z += _mm_cvtss_f32(_mm_add_ss(two, _mm_shuffle_ps(two, two, 1)));
#else
        int sum[Lanes]{};
        for (int r : m.index)
            for (int k = 0; k < Lanes; ++k) sum[k] += head.key[r][k];
        for (int k = 0; k < Rank; ++k) z += sum[k] * q[k];
        for (int k = Rank; k < Lanes; ++k)
        {
            const float h = std::clamp(sum[k] * head.keyScale[k] + q[k], 0.f, 1.f);
            z += h * h * head.out[k - Rank];
        }
#endif
        out[i] = z;
    }
}

namespace {
struct FileHeader {
    char magic[8] = {'A','S','T','R','A','P','R','2'};
    uint32_t order = 0x01020304, bytes = sizeof(MovePolicy);
    uint32_t table = 0, payload = 0;
};
static_assert(sizeof(FileHeader) == 24 && std::is_trivially_copyable_v<MovePolicy>);
static_assert(sizeof(MovePolicy) == sizeof(MovePolicy::encoder) + sizeof(MovePolicy::Head));
uint32_t checksum(const void* ptr, size_t n) {
    const auto* p = static_cast<const unsigned char*>(ptr);
    uint32_t h = 2166136261u;
    while (n--) h = (h ^ *p++) * 16777619u;
    return h;
}
bool valid(const MovePolicy::Head& h) {
    if (!(h.gain >= 0 && h.gain <= 8)) return false;
    for (int i=0; i<MovePolicy::Lanes; ++i)
        if (!(std::abs(h.offset[i]) <= 64 && h.scale[i] > 0 && h.scale[i] <= 1
              && h.keyScale[i] > 0 && h.keyScale[i] <= 1)) return false;
    for (float x : h.out)
        if (!(std::abs(x) <= 64)) return false;
    return true;
}
// A policy of the first kind: rank 4 and no hidden lanes.
struct OldHead {
    float gain, scale[4], offset[4], keyScale[4];
    int8_t weight[4][MovePolicy::Inputs];
    int8_t key[MovePolicy::Gain][4];
    int16_t bias[MovePolicy::Gain];
};
constexpr size_t OldBytes = sizeof(MovePolicy::encoder) + sizeof(OldHead);
static_assert(sizeof(FileHeader) + OldBytes == 212916);
}

bool MovePolicy::save(const char* path) const {
    if (!valid(head)) return false;
    FileHeader hdr;
    hdr.table = checksum(PolicyWeights, sizeof PolicyWeights);
    hdr.payload = checksum(this, sizeof *this);
    FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    bool ok = std::fwrite(&hdr, sizeof hdr, 1, f) == 1 && std::fwrite(this,sizeof *this,1,f) == 1;
    return std::fclose(f)==0 && ok;
}

bool MovePolicy::load(const char* path) {
    FILE* f = std::fopen(path,"rb");
    if (!f) return false;
    std::vector<unsigned char> bytes(sizeof(FileHeader) + sizeof(MovePolicy));
    const size_t n = std::fread(bytes.data(),1,bytes.size(),f);
    const bool ok = std::getc(f)==EOF && !std::ferror(f);
    return !std::fclose(f) && ok && decode(bytes.data(),n);
}

bool MovePolicy::decode(const void* data, size_t n) {
    FileHeader hdr, want;
    auto tmp = std::make_unique<MovePolicy>();
    if (n == sizeof hdr + OldBytes)
    {
        OldHead old;
        const auto* body = static_cast<const char*>(data) + sizeof hdr;
        std::memcpy(&hdr,data,sizeof hdr);
        std::memcpy(static_cast<void*>(tmp->encoder),body,sizeof encoder);
        std::memcpy(&old,body + sizeof encoder,sizeof old);
        if (std::memcmp(hdr.magic,"ASTRAPR1",8) || hdr.order != want.order || hdr.bytes != OldBytes
            || hdr.table != checksum(PolicyWeights,sizeof PolicyWeights) || hdr.payload != checksum(body,OldBytes)) return false;
        auto& h = tmp->head;
        std::memset(static_cast<void*>(&h),0,sizeof h);
        h.gain = old.gain;
        std::fill_n(h.scale,Lanes,1.f);
        std::fill_n(h.keyScale,Lanes,1.f);
        for (int k = 0; k < 4; ++k)
        {
            h.scale[k] = old.scale[k], h.offset[k] = old.offset[k], h.keyScale[k] = old.keyScale[k];
            std::memcpy(h.weight[k],old.weight[k],Inputs);
            for (int r = 0; r < Gain; ++r) h.key[r][k] = old.key[r][k];
        }
        std::memcpy(h.bias,old.bias,sizeof old.bias);
        if (!valid(h)) return false;
        *this = *tmp;
        return true;
    }
    if (n != sizeof hdr + sizeof(MovePolicy)) return false;
    std::memcpy(&hdr,data,sizeof hdr);
    std::memcpy(static_cast<void*>(tmp.get()),static_cast<const char*>(data)+sizeof hdr,sizeof *tmp);
    if (std::memcmp(hdr.magic,want.magic,8) || hdr.order != want.order || hdr.bytes != want.bytes
        || hdr.table != checksum(PolicyWeights,sizeof PolicyWeights)
        || hdr.payload != checksum(tmp.get(),sizeof *tmp) || !valid(tmp->head)) return false;
    *this = *tmp;
    return true;
}
} // namespace astra63
