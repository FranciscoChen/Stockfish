// SPDX-License-Identifier: GPL-3.0-or-later
// The quiescence search follows Stockfish's qsearch in spirit (stand pat, SEE
// pruning, evasions when in check) without its tables and history heuristics.
#include "leaf.h"

#include <cstdio>

#include <algorithm>
#include <cmath>

#include "evaluate.h"
#include "astra/pair_weights.h"
#include "movegen.h"
#include "params.h"
#include "syzygy/tbprobe.h"
#include "uci.h"

namespace Stockfish {

namespace {
using PairPtr = std::shared_ptr<const AstraWeights>;

const PairPtr& embedded() {
    static const PairPtr pair = [] {
        auto w = std::make_shared<AstraWeights>();
        astra63::check(w->decode(AstraPairBytes, sizeof AstraPairBytes),
                       "invalid embedded Astra pair");
        return w;
    }();
    return pair;
}

PairPtr& selected() {  // through std::atomic_load / atomic_store only
    static PairPtr pair = embedded();
    return pair;
}

// Outside check, prove a legal move exists cheaply before generating the full list.
bool stalemate(const Position& pos) {
    const Color us = pos.side_to_move();
    if (pawn_single_push_bb(us, pos.pieces(us, PAWN) & ~pos.blockers_for_king(us)) & ~pos.pieces())
        return false;
    if (Attacks::attacks_bb(KING, pos.square<KING>(us)) & ~pos.pieces(us) & ~pos.threats_by(ALL_PIECES))
        return false;
    return !MoveList<ALL>(pos).size();
}

}  // namespace

bool load_astra(const std::string& file) {
    PairPtr pair;  // <none>
    if (file.empty() || file == "<embedded>")
        pair = embedded();
    else if (file != "<none>")
    {
        auto w = std::make_shared<AstraWeights>();
        if (!w->load(file.c_str()))
            return false;
        pair = std::move(w);
    }
    std::atomic_store(&selected(), pair);
    return true;
}

PairPtr astra() {
    return std::atomic_load(&selected());
}

Leaf::Leaf(const Eval::NNUE::Network& net) :
    boards(MAX_PLY + 2),
    states(MAX_PLY + 2),
    ready(MAX_PLY + 2),
    seen(Seens),
    network(net),
    accumulators(std::make_unique<Eval::NNUE::AccumulatorStack>()),
    caches(std::make_unique<Eval::NNUE::AccumulatorCaches>(net)) {}

void Leaf::set_board(int i, const Position& pos) {
    Net::Board& b = boards[i];
    b.stm    = pos.side_to_move();
    b.rule50 = std::min(pos.rule50_count(), 127);
    b.occ    = pos.pieces();
    for (Color c : {WHITE, BLACK})
        for (PieceType t = PAWN; t <= KING; ++t)
            b.by[c][t] = pos.pieces(c, t);
    ready[i] = 0;
}

// The state is computed in one step from the deepest ready one above it, however
// many moves lie between.
const astra63::PairState& Leaf::ensure_pair_state() {
    const astra63::Pair pair = weights->pair();
    int                 j    = depth;
    while (j >= 0 && !ready[j])
        --j;
    if (j < 0)
        pair.rebuild(states[0], boards[0]), ready[0] = 1, j = 0;
    if (j < depth)
        pair.advance(states[depth], states[j], boards[j], boards[depth]), ready[depth] = 1;
    return states[depth];
}

WDL Leaf::pair_value() {
    // A capture tried here is often a position of the tree later, and captures in another order meet again.
    Seen& e = seen[seenKey & (Seens - 1)];
    if (e.key == seenKey) { return e.value; }

    const auto v = weights->pair().eval(boards[depth], ensure_pair_state()).wdl(astra63::Split);
    return e = {seenKey, {v.win, v.draw, v.loss}}, e.value;
}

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
    ++valued;
    best = Move::none();
    childReusable = true;
    if (weights)
    {
        const WDL v = qsearch_pair(pos, -2, 2, ply, 0);
        if (best)
            bestChild = {v.l, v.d, v.w};
        return v;
    }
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
    {
        childReusable = false;
        return inCheck ? VALUE_DRAW : Eval::evaluate(network, pos, *accumulators, *caches);
    }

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

// The same search over the pair's values (Q = win - loss decides), keeping the
// chosen line's draw probability. At its depth limit it values checks too:
// the pair has a fact for them.
WDL Leaf::qsearch_pair(Position& pos, float alpha, float beta, int ply, int qply) {
    ++qnodes;
    const bool inCheck = pos.checkers();

    // Recursion bypasses the tree's terminal tests. Checkmate takes priority
    // over the halfmove clock, including on the last allowed quiescence ply.
    if (insufficient_material(pos) || (!inCheck && stalemate(pos)))
        return {0, 1, 0};
    if (pos.rule50_count() >= 100)
        return inCheck && !MoveList<EVASIONS>(pos).size() ? WDL{0, 0, 1} : WDL{0, 1, 0};
    if (qply && tbCardinality >= popcount(pos.pieces()) && !pos.rule50_count()
        && !pos.can_castle(ANY_CASTLING))
    {
        if (inCheck && !MoveList<EVASIONS>(pos).size())
            return {0, 0, 1};
        Tablebases::ProbeState state;
        const int wdl = Tablebases::probe_wdl(pos, &state);
        if (state != Tablebases::FAIL)
        {
            const int v = rule50 ? (wdl > 1) - (wdl < -1) : (wdl > 0) - (wdl < 0);
            return {float(v > 0), float(!v), float(v < 0)};
        }
    }
    if (ply >= MAX_PLY - 2 || qply >= param(QSearchPlies))
    {
        if (inCheck && !MoveList<EVASIONS>(pos).size())
            return {0, 0, 1};
        childReusable = false;
        return seenKey = value_key(pos), pair_value();
    }

    WDL   best{0, 0, 1};
    float bestQ = -2;
    if (!inCheck)
    {
        // A mate at a side of the board is exact: no need to ask the pair.
        if (const Net::Board& b = boards[depth]; astra63::Rim::near(b))
        {
            int box, other;
            if (astra63::Rim::worst(b, astra63::Experts::Sight(b), 1 - b.stm, box, other) == 5)
                return {1, 0, 0};
        }
        seenKey = value_key(pos), best = pair_value(), bestQ = best.q();
        if (bestQ >= beta)
            return best;
        alpha = std::max(alpha, bestQ);
    }

    ExtMove  moves[MAX_MOVES];
    ExtMove* end = moves;
    {
        Move  list[MAX_MOVES];
        Move* last = inCheck ? generate<EVASIONS>(pos, list) : generate<CAPTURES>(pos, list);
        for (Move* m = list; m != last; ++m)
        {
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
        const WDL c = qsearch_pair(pos, -beta, -alpha, ply + 1, qply + 1);
        undo_move(pos, *m);
        const WDL   v{c.l, c.d, c.w};
        const float q = v.q();

        if (q > bestQ)
        {
            best = v, bestQ = q;
            if (!qply && q > alpha)
                this->best = *m;
            if (q > alpha)
            {
                alpha = q;
                if (q >= beta)
                    break;
            }
        }
    }
    return best;  // in check with no legal evasion: mated, a loss
}

}  // namespace Stockfish
