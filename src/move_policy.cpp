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
                      : pawn_attacks_bb<BLACK>(p.pieces(us, PAWN))) {}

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
    if (!castle)
    {
        Bitboard occ = pos.pieces() ^ from;
        if (ep)
            occ ^= make_square(file_of(to), rank_of(from));
        const Bitboard reach = land == PAWN ? Attacks::attacks_bb(PAWN, to, us)
                             : land == KING || land == KNIGHT ? Attacks::attacks_bb(land, to)
                             : Attacks::attacks_bb(land, to, occ);
        targets = reach & occ & pos.pieces(~us) & ~pos.pieces(KING);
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
        uint16_t(Special + special)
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
    float q[Rank];
    for (int k = 0; k < Rank; ++k)
    {
        const float u = project_policy(x.data(),head.weight[k]) * (head.scale[k]/16129.f) + head.offset[k];
        q[k] = (u / (1 + std::abs(u))) * head.keyScale[k];
    }
    const Features features(pos);
    for (int i = 0; i < n; ++i)
    {
        const Action m = features(moves[i]);
        int sum[Rank]{}, bias = 0;
        for (int r : m.index)
        {
            bias += head.bias[r];
            for (int k = 0; k < Rank; ++k) sum[k] += head.key[r][k];
        }
        float z = head.gain * (m.table / 32.f) + bias / 256.f;
        for (int k = 0; k < Rank; ++k) z += sum[k] * q[k];
        out[i] = z;
    }
}

namespace {
struct FileHeader {
    char magic[8] = {'A','S','T','R','A','P','R','1'};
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
    for (int i=0; i<MovePolicy::Rank; ++i)
        if (!(std::abs(h.offset[i]) <= 64 && h.scale[i] > 0 && h.scale[i] <= 1
              && h.keyScale[i] > 0 && h.keyScale[i] <= 1)) return false;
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
    const bool ok = std::fread(bytes.data(),bytes.size(),1,f) == 1 && std::getc(f)==EOF && !std::ferror(f);
    return !std::fclose(f) && ok && decode(bytes.data(),bytes.size());
}

bool MovePolicy::decode(const void* data, size_t n) {
    FileHeader hdr, want;
    if (n != sizeof hdr + sizeof(MovePolicy)) return false;
    auto tmp = std::make_unique<MovePolicy>();
    std::memcpy(&hdr,data,sizeof hdr);
    std::memcpy(static_cast<void*>(tmp.get()),static_cast<const char*>(data)+sizeof hdr,sizeof *tmp);
    if (std::memcmp(hdr.magic,want.magic,8) || hdr.order != want.order || hdr.bytes != want.bytes
        || hdr.table != checksum(PolicyWeights,sizeof PolicyWeights)
        || hdr.payload != checksum(tmp.get(),sizeof *tmp) || !valid(tmp->head)) return false;
    *this = *tmp;
    return true;
}
} // namespace astra63
