// SPDX-License-Identifier: GPL-3.0-or-later
// The quiescence search follows Stockfish's qsearch in spirit (stand pat, SEE
// pruning, evasions when in check) without its tables and history heuristics.
#include "leaf.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "incbin/incbin.h"
#include "movegen.h"
#include "params.h"
#include "syzygy/tbprobe.h"

INCBIN(Nets, "astra/nets.bin");

namespace Stockfish {

namespace {
using NetsPtr = std::shared_ptr<const Nets>;

// A file: the value network, then the policy (astra/file.h).
NetsPtr decode(const unsigned char* p, usize size) {
    auto n = std::make_shared<Nets>();
    if (size != usize(pivot::NetBytes) && size != usize(pivot::OldBytes))
        return nullptr;
    pivot::transfer(n->value, n->policy, [&](void* to, usize k) { return std::memcpy(to, p, k), p += k, true; }, size == usize(pivot::NetBytes));
    n->value.expand();
    return n;
}

const NetsPtr& embedded() {
    static const NetsPtr n = decode(gNetsData, gNetsSize);
    return n;
}

NetsPtr& selected() {  // through std::atomic_load / atomic_store only
    static NetsPtr n = embedded();
    return n;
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

bool load_nets(const std::string& file) {
    NetsPtr n;
    if (file.empty() || file == "<embedded>")
        n = embedded();
    else if (FILE* f = std::fopen(file.c_str(), "rb"))
    {
        std::vector<unsigned char> bytes(pivot::NetBytes + 1);
        bytes.resize(std::fread(bytes.data(), 1, bytes.size(), f));
        std::fclose(f);
        n = decode(bytes.data(), bytes.size());
    }
    if (n)
        std::atomic_store(&selected(), n);
    return bool(n);
}

NetsPtr nets() { return std::atomic_load(&selected()); }

// The sums depend only on where the pieces stand, so they are brought up to
// date in one step from the last position valued, wherever it was.
int Leaf::think(const Position& pos) {
    weights->value.advance(state, ready ? &state : nullptr, pos);
    ready = true;
    return weights->value.evaluate(state, pos, context);
}

WDL Leaf::value(const Position& pos) {
    // A capture tried here is often a position of the tree later, and captures in another order meet again.
    const u64 key = value_key(pos);
    Seen&     e   = seen[key & (Seens - 1)];
    if (e.key != key)
    {
        const float q = std::tanh(think(pos) / ValueUnit);
        e = {key, {(1 + q) / 2, 0, (1 - q) / 2}};
    }
    return e.value;
}

void Leaf::policy(const Position& pos, const Move* moves, int n, int* out) {
    weights->policy.alone(pos, context, moves, n, out);
}

WDL Leaf::evaluate(Position& pos, int ply) {
    ++valued;
    best          = Move::none();
    childReusable = true;
    const WDL v   = search(pos, -2, 2, ply, 0);
    if (best)
        bestChild = {v.l, v.d, v.w};
    return v;
}

// Q = win - loss decides. At the depth limit it values checks too: the network
// sees them among the attacks on the king.
WDL Leaf::search(Position& pos, float alpha, float beta, int ply, int qply) {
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
        return value(pos);
    }

    WDL   best{0, 0, 1};
    float bestQ = -2;
    if (!inCheck)
    {
        best = value(pos), bestQ = best.q();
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
        const WDL c = search(pos, -beta, -alpha, ply + 1, qply + 1);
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
