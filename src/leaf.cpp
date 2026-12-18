// SPDX-License-Identifier: GPL-3.0-or-later
// The quiescence search follows Stockfish's qsearch in spirit (stand pat, SEE
// pruning, evasions when in check) without its tables and history heuristics.
#include "leaf.h"

#include <algorithm>
#include <cmath>

#include "evaluate.h"
#include "movegen.h"
#include "params.h"
#include "uci.h"

namespace Stockfish {

Leaf::Leaf(const Eval::NNUE::Network& net) :
    network(net),
    accumulators(std::make_unique<Eval::NNUE::AccumulatorStack>()),
    caches(std::make_unique<Eval::NNUE::AccumulatorCaches>(net)) {}

// The WDL model is calibrated near equality, where centipawns are not, and
// flat once a side is clearly winning, where centipawns still rank positions
// (and fall as the 50-move count grows). Q keeps TailWeight of its range for
// tanh(pawns / TailScale), so it still prefers +9 to +4 and progress to
// shuffling, while a proven result stays above any evaluation.
WDL to_wdl(Value v, const Position& pos) {
    const float w    = UCIEngine::win_rate_model(v, pos);
    const float l    = UCIEngine::win_rate_model(-v, pos);
    const float tail = paramf(TailWeight, 1000);
    const float q    = (1 - tail) * (w - l)
                  + tail * std::tanh(UCIEngine::to_cp(v, pos) / (100 * paramf(TailScale, 100)));
    const float d    = std::min(1 - w - l, 1 - std::abs(q));
    return {(1 - d + q) / 2, d, (1 - d - q) / 2};
}

WDL Leaf::evaluate(Position& pos, int ply) {
    best            = Move::none();
    const Value v   = qsearch(pos, -VALUE_INFINITE, VALUE_INFINITE, ply, 0);
    if (best)
    {
        do_move(pos, best);
        bestChild = to_wdl(-v, pos);
        undo_move(pos, best);
    }
    return to_wdl(v, pos);
}

Value Leaf::qsearch(Position& pos, Value alpha, Value beta, int ply, int qply) {
    ++qnodes;
    const bool inCheck = pos.checkers();

    if (ply >= MAX_PLY - 2 || qply >= param(QSearchPlies))
        return inCheck ? VALUE_DRAW : Eval::evaluate(network, pos, *accumulators, *caches);

    Value best = -VALUE_INFINITE;
    if (!inCheck)
    {
        best = Eval::evaluate(network, pos, *accumulators, *caches);
        if (best >= beta)
            return best;
        alpha = std::max(alpha, best);
    }

    ExtMove moves[MAX_MOVES];
    ExtMove* end = moves;
    {
        Move list[MAX_MOVES];
        Move* last = inCheck ? generate<EVASIONS>(pos, list) : generate<CAPTURES>(pos, list);
        for (Move* m = list; m != last; ++m)
        {
            // Most valuable victim first, then least valuable attacker.
            const Piece victim = pos.piece_on(m->to_sq());
            *end         = *m;
            end++->value = 8 * PieceValue[victim] - type_of(pos.moved_piece(*m))
                         + (m->type_of() == PROMOTION ? QueenValue : 0);
        }
    }
    std::sort(moves, end, [](const ExtMove& a, const ExtMove& b) { return a.value > b.value; });

    for (ExtMove* m = moves; m != end; ++m)
    {
        if (!inCheck && !pos.see_ge(*m))
            continue;

        do_move(pos, *m);
        const Value v = -qsearch(pos, -beta, -alpha, ply + 1, qply + 1);
        undo_move(pos, *m);

        if (v > best)
        {
            best = v;
            if (!qply && v > alpha)
                this->best = *m;
            if (v > alpha)
            {
                alpha = v;
                if (v >= beta)
                    break;
            }
        }
    }

    // In check with no legal evasion: mated.
    return inCheck && end == moves ? mated_in(ply) : best;
}

}  // namespace Stockfish
