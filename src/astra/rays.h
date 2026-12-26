// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "../attacks.h"
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace astra63 {

// What bishops and rooks standing on any of these squares would hit, all of them and all eight directions at once.
struct Rays {
    using Bitboard = Stockfish::Bitboard;
    Bitboard bishop = 0, rook = 0;
    Rays() = default;
    Rays(Bitboard from, Bitboard occ) : Rays(from, occ, from, occ) {}
    // Rooks and bishops on squares and boards of their own.
    Rays(Bitboard rooks, Bitboard occR, Bitboard bishops, Bitboard occB) {
#if defined(__AVX2__)
        constexpr long long A = 0x0101010101010101ll, NotA = ~A, NotH = ~(A << 7);
        const __m256i step = _mm256_setr_epi64x(8, 1, 9, 7), two = _mm256_slli_epi64(step, 1), four = _mm256_slli_epi64(step, 2), empty = _mm256_setr_epi64x(~occR, ~occR, ~occB, ~occB), x = _mm256_setr_epi64x(rooks, rooks, bishops, bishops);
        const __m256i up = _mm256_setr_epi64x(-1, NotA, NotA, NotH), down = _mm256_setr_epi64x(-1, NotH, NotH, NotA);
        __m256i g = x, p = _mm256_and_si256(empty, up), h = x, q = _mm256_and_si256(empty, down);
        const auto run = [&](__m256i s, bool last) {
            g = _mm256_or_si256(g, _mm256_and_si256(p, _mm256_sllv_epi64(g, s))); h = _mm256_or_si256(h, _mm256_and_si256(q, _mm256_srlv_epi64(h, s)));
            if (!last) p = _mm256_and_si256(p, _mm256_sllv_epi64(p, s)), q = _mm256_and_si256(q, _mm256_srlv_epi64(q, s));
        };
        run(step, false); run(two, false); run(four, true);
        const __m256i r = _mm256_or_si256(_mm256_and_si256(_mm256_sllv_epi64(g, step), up), _mm256_and_si256(_mm256_srlv_epi64(h, step), down));
        const __m128i lo = _mm256_castsi256_si128(r), hi = _mm256_extracti128_si256(r, 1);
        rook = _mm_cvtsi128_si64(lo) | _mm_extract_epi64(lo, 1); bishop = _mm_cvtsi128_si64(hi) | _mm_extract_epi64(hi, 1);
#else
        while (rooks) rook |= Stockfish::Attacks::both_attacks_bb(Stockfish::pop_lsb(rooks), occR).second;
        while (bishops) bishop |= Stockfish::Attacks::both_attacks_bb(Stockfish::pop_lsb(bishops), occB).first;
#endif
    }
};

}
