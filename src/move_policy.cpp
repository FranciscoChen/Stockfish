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
    pos(p), table(p), us(p.side_to_move()), attacked(p.threats_by(ALL_PIECES)), pawns(p.threats_by(PAWN)),
    major(p.pieces(~us, ROOK, QUEEN)),
    cover(us == WHITE ? pawn_attacks_bb<WHITE>(p.pieces(us, PAWN))
                      : pawn_attacks_bb<BLACK>(p.pieces(us, PAWN))), before(p.pieces()) {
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
            const Bitboard a = reach[s] = Attacks::attacks_bb(x, s, p.pieces());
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
    alone = danger & ~once[0], soft = p.pieces(~us) & ~once[1];
}

Bitboard MovePolicy::Features::reaching(Square s) const {
    if (!(known & s)) known |= s, reached[s] = pos.attackers_to(s);
    return reached[s];
}
int MovePolicy::Features::cheapest(Bitboard men) const {
    return !men ? 0 : men & pos.pieces(PAWN) ? PAWN : men & pos.pieces(KNIGHT) ? KNIGHT : men & pos.pieces(BISHOP) ? BISHOP
         : men & pos.pieces(ROOK) ? ROOK : men & pos.pieces(QUEEN) ? QUEEN : KING;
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
    Action a;
    a.table = 0;
    for (int i : table.indices(m, check))
        a.table += PolicyWeights[i];

    // A vacated source can open an attack on the landing square. SEE only
    // needs to run if one of the two squares is on an enemy attack.
    const bool losing = m.type_of() == NORMAL && mover != KING
                     && (attacked & (from | to)) && !pos.see_ge(m);
    int saved = 0, made = 0, n = 5;
    if (!castle)
    {
        const Bitboard ends = square_bb(from) | to, occ = before ^ from, others = before & ~ends & ~pos.pieces(us, KING);
        const auto hits = [&](PieceType x, Bitboard occupied) { return x == PAWN ? Attacks::attacks_bb(PAWN, to, us) : Attacks::attacks_bb(x, to, occupied); };
        const Bitboard now = hits(land, occ), was = mover == PAWN ? Attacks::attacks_bb(PAWN, from, us) : reach[from];
        if (!losing)
        {
            // Problems: what the move takes out of danger (itself, a man it now guards, or by removing the attacker) and what it newly endangers.
            Bitboard safe = (danger & from) | (danger & ~from & alone & now);
            if (victim && !ep)
                safe |= danger & ~twice & (victim == PAWN ? Attacks::attacks_bb(PAWN, to, ~us) : reach[to]);
            const Bitboard targets = now & occ & pos.pieces(~us) & ~pos.pieces(KING);
            const Bitboard above = land == PAWN ? ~pos.pieces(PAWN) : land == KNIGHT || land == BISHOP ? major : land == ROOK ? pos.pieces(QUEEN) : 0;
            saved = std::min(2, popcount(safe)), made = std::min(2, popcount(targets & ~loose & (soft | above)));
        }
        const auto put = [&](Bitboard men, int first) {
            for (; men; men &= men - 1)
            {
                const Square s = lsb(men);
                const Piece v = pos.piece_on(s);
                const int q = relative_square(us, s), f = q & 7;
                a.index[n++] = uint16_t(first + ((type_of(v) - PAWN) * 2 + (color_of(v) == us)) * 32 + (q >> 3) * 4 + std::min(f, 7 - f));
            }
        };
        const Bitboard same = promo ? 0 : now & was;
        put(now & others & ~same, Gained + t * 384);
        put(was & others & ~same, Lost + p * 384);
        // Only a slider behind the moving man changes what reaches the square it goes to.
        const Bitboard behind = (Attacks::attacks_bb(QUEEN, to, 0) & from ? pos.attackers_to(to, occ | to) : reaching(to)) & ~ends;
        const Bitboard under = reaching(from) & ~ends;
        a.index[n++] = uint16_t(BehindTo + (t * 7 + cheapest(behind & pos.pieces(~us))) * 7 + cheapest(behind & pos.pieces(us)));
        a.index[n++] = uint16_t(BehindFrom + (p * 7 + cheapest(under & pos.pieces(~us))) * 7 + cheapest(under & pos.pieces(us)));
    }
    const int special = ep ? 1 : castle ? 2 + !shortSide : promo ? 4 + m.promotion_type() - KNIGHT : 0;
    a.index[0] = uint16_t(((p * 6 + victim) * 2 + check) * 2 + losing);
    a.index[1] = uint16_t(SquareTo + t * 64 + relative_square(us, to));
    a.index[2] = uint16_t(SquareFrom + p * 64 + relative_square(us, from));
    a.index[3] = uint16_t(Special + special);
    a.index[4] = uint16_t(Problems + ((std::min(3, popcount(danger)) * 3 + saved) * 3 + made) * 2 + losing);
    a.n = int16_t(n);
    return a;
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
                x[(4*e + b)*crossed::N + j] = uint8_t((h[b/2][j] * h[b%2][j + crossed::N] + 64) >> 7);
    }
    auto* a = x.data() + Products;
    std::fill_n(a, 4*Quads - Products, 0);
    a[popcount(pos.pieces()) - 2] = 126;
    a[31] = uint8_t((std::min(pos.rule50_count(), 99)*126 + 49)/99);
    a[32] = 126 * bool(pos.checkers());
    for (int i = 0; i < 4; ++i)
        a[33+i] = 126 * bool(pos.can_castle(CastlingRights(1 << (i ^ (2*us)))));
    a[37] = 126 * (pos.ep_square() != SQ_NONE);
}

// Board numbers x weights for all lanes, four numbers at a time; four zeros cost nothing. 2 * 126 * 127 fits in 16 bits.
static void project_policy(const MovePolicy::Input& x, const MovePolicy::Head& head, int* out) {
#if defined(__AVX2__)
    static_assert(MovePolicy::Lanes % 8 == 0);
    constexpr int V = MovePolicy::Lanes / 8;
    __m256i sum[V];
    for (auto& s : sum) s = _mm256_setzero_si256();
    const auto one = _mm256_set1_epi16(1);
    for (int i = 0; i < MovePolicy::Quads; i += 8)
    {
        const auto block = _mm256_load_si256(reinterpret_cast<const __m256i*>(x.data() + 4*i));
        unsigned some = ~unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(block, _mm256_setzero_si256())))) & (i + 8 > MovePolicy::Quads ? (1u << (MovePolicy::Quads - i)) - 1 : 255u);
        for (; some; some &= some - 1)
        {
            const int k = i + __builtin_ctz(some);
            int four;
            std::memcpy(&four, x.data() + 4*k, 4);
            const auto v = _mm256_set1_epi32(four);
            for (int j = 0; j < V; ++j)
                sum[j] = _mm256_add_epi32(sum[j], _mm256_madd_epi16(one, _mm256_maddubs_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(head.weight[k][8*j])))));
        }
    }
    for (int j = 0; j < V; ++j) _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 8*j), sum[j]);
#else
    for (int j = 0; j < MovePolicy::Lanes; ++j) out[j] = 0;
    for (int k = 0; k < MovePolicy::Quads; ++k)
        for (int j = 0; j < MovePolicy::Lanes; ++j)
            for (int i = 0; i < 4; ++i) out[j] += x[4*k + i] * head.weight[k][j][i];
#endif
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
    int board[Lanes];
    project_policy(x, head, board);
    for (int k = 0; k < Lanes; ++k)
    {
        const float u = board[k] * (head.scale[k]*(128/16129.f)) + head.offset[k];
        q[k] = k < Rank ? (u / (1 + std::abs(u))) * head.keyScale[k] : u;
    }
    const Features features(pos);
    for (int i = 0; i < n; ++i)
    {
        const Action m = features(moves[i]);
        int bias = 0;
        for (int j = 0; j < m.n; ++j) bias += head.row[m.index[j]].bias;
        float z = head.gain * (m.table / 32.f) + bias / 256.f;
#if defined(__AVX2__)
        static_assert(Rank == 8 && Hidden % 8 == 0);
        constexpr int V = Lanes / 8;  // eight lanes a register
        __m128i sum[V];
        {
            __m256i two[V / 2];
            __m128i last = _mm_setzero_si128();
            for (auto& x : two) x = _mm256_setzero_si256();
            for (int j = 0; j < m.n; ++j)
            {
                const int8_t* k = head.row[m.index[j]].key;
                for (int v = 0; v < V / 2; ++v)
                    two[v] = _mm256_add_epi16(two[v], _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k + 16*v))));
                if constexpr (V & 1)
                    last = _mm_add_epi16(last, _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(k + 8*(V-1)))));
            }
            for (int v = 0; v < V / 2; ++v) sum[2*v] = _mm256_castsi256_si128(two[v]), sum[2*v + 1] = _mm256_extracti128_si256(two[v], 1);
            if constexpr (V & 1) sum[V-1] = last;
        }
        const auto real = [](__m128i v) { return _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v)); };
        __m256 total = _mm256_mul_ps(real(sum[0]), _mm256_load_ps(q));
        for (int j = 0; j < V - 1; ++j)
        {
            const auto h = _mm256_min_ps(_mm256_set1_ps(1), _mm256_max_ps(_mm256_setzero_ps(),
                _mm256_add_ps(_mm256_mul_ps(real(sum[j + 1]), _mm256_loadu_ps(head.keyScale + Rank + 8*j)), _mm256_load_ps(q + Rank + 8*j))));
            total = _mm256_add_ps(total, _mm256_mul_ps(_mm256_mul_ps(h, h), _mm256_loadu_ps(head.out + 8*j)));
        }
        const __m128 half = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total,1));
        const __m128 two = _mm_add_ps(half, _mm_movehl_ps(half, half));
        z += _mm_cvtss_f32(_mm_add_ss(two, _mm_shuffle_ps(two, two, 1)));
#else
        int sum[Lanes]{};
        for (int j = 0; j < m.n; ++j)
            for (int k = 0; k < Lanes; ++k) sum[k] += head.row[m.index[j]].key[k];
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
    char magic[8] = {'A','S','T','R','A','P','R','3'};
    uint32_t order = 0x01020304, bytes = sizeof(MovePolicy);
    uint32_t table = 0, payload = 0;
};
static_assert(sizeof(FileHeader) == 24 && std::is_trivially_copyable_v<MovePolicy>);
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
