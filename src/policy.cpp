// SPDX-License-Identifier: GPL-3.0-or-later
#include "policy.h"

#include <algorithm>
#include <cmath>

#include "bitboard.h"
#include "params.h"
#include "position.h"
#include "quiet_weights.h"

namespace Stockfish {

namespace {

// The L5 table scorer from the show-l5 Stockfish master: five int8 lookups,
// 32 units per logit. The table was trained on non-capturing, non-promoting moves.
auto quiet_scorer(const Position& pos) {
    using namespace QuietWeights;
    const Color us    = pos.side_to_move();
    const int   flip  = us == WHITE ? 0 : 56;
    const int   phase = (pos.count<ALL_PIECES>() - 1) / 8;
    const int   king  = 384 * (int(pos.square<KING>(~us)) ^ flip);

    const Bitboard own   = pos.pieces(us, PAWN);
    const Bitboard cover = us == WHITE ? pawn_attacks_bb<WHITE>(own) : pawn_attacks_bb<BLACK>(own);
    const Bitboard pawns = pos.threats_by(PAWN), knights = pos.threats_by(KNIGHT);
    const Bitboard bishops = pos.threats_by(BISHOP), rooks = pos.threats_by(ROOK);
    const Bitboard queens  = pos.threats_by(QUEEN);
    auto           risk    = [=](Square s) {
        return bool(pawns & s) + 2 * bool(cover & s) + 4 * bool(knights & s)
             + 8 * bool(bishops & s) + 16 * bool(rooks & s) + 32 * bool(queens & s);
    };

    return [=, &pos](Move m) {
        const Square to    = m.type_of() == CASTLING
                             ? relative_square(us, m.to_sq() > m.from_sq() ? SQ_G1 : SQ_C1)
                             : m.to_sq();
        const int    piece = type_of(pos.moved_piece(m)) - PAWN;
        const int    src   = 64 * piece + (int(m.from_sq()) ^ flip);
        const int    t = int(to) ^ flip, dst = 64 * piece + t;
        const int    a = risk(m.from_sq()), b = risk(to);
        const int    danger = (a & 3) + 4 * bool(a & 60);
        return MovePhase[64 * (384 * phase + src) + t] + TheirKingTo[king + dst]
             + RiskFrom[64 * src + a] + RiskTo[64 * dst + b]
             + Transition[512 * (6 * phase + piece) + 64 * danger + b];
    };
}

}  // namespace

void policy_priors(const Position& pos, const Move* moves, int n, float* out) {
    const auto quiet   = quiet_scorer(pos);
    float      maxQuiet = -1e9f;
    bool       tactical[MAX_MOVES];

    for (int i = 0; i < n; ++i)
    {
        const Move m = moves[i];
        tactical[i]  = m.type_of() == PROMOTION || pos.capture(m);
        if (!tactical[i])
            maxQuiet = std::max(maxQuiet, out[i] = quiet(m) / 32.0f);
    }
    if (maxQuiet == -1e9f)
        maxQuiet = 0;

    float maxLogit = -1e9f;
    for (int i = 0; i < n; ++i)
    {
        const Move m = moves[i];
        float      logit;
        if (tactical[i])
        {
            int cn = 0;
            if (pos.capture(m))
            {
                const Piece victim =
                  m.type_of() == EN_PASSANT ? make_piece(~pos.side_to_move(), PAWN) : pos.piece_on(m.to_sq());
                cn += pos.see_ge(m) ? param(PolicyCaptureGood) : param(PolicyCaptureBad);
                cn += param(PolicyCaptureGain) * PieceValue[victim] / PawnValue;
            }
            if (m.type_of() == PROMOTION)
                cn += m.promotion_type() == QUEEN ? param(PolicyPromotion) : param(PolicyUnderpromotion);
            logit = cn / 100.0f;
        }
        else
            logit = out[i] - maxQuiet;

        if (pos.gives_check(m))
            logit += param(PolicyCheck) / 100.0f;

        out[i]   = logit / paramf(PolicyTemp, 100);
        maxLogit = std::max(maxLogit, out[i]);
    }

    float sum = 0;
    for (int i = 0; i < n; ++i)
        sum += out[i] = std::exp(out[i] - maxLogit);
    for (int i = 0; i < n; ++i)
        out[i] /= sum;
}

}  // namespace Stockfish
