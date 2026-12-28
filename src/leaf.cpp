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

// A file: the value network as its trainer writes it (every table, then for each
// of the 8 sets its layers, output weights and bias), then the policy's tables.
NetsPtr decode(const unsigned char* p, usize size) {
    auto       n    = std::make_shared<Nets>();
    const auto take = [&](void* to, usize k) {
        const bool ok = size >= k;
        if (ok)
            std::memcpy(to, p, k), p += k, size -= k;
        return ok;
    };
    auto& v  = n->value;
    bool  ok = take(v.piece, sizeof v.piece) && take(v.opponent, sizeof v.opponent)
           && take(v.pair, offsetof(trial::ValueWeights, site) + sizeof v.site - offsetof(trial::ValueWeights, pair));
    for (auto& s : v.stage)
    {
        ok = ok && take(s.first.weight, sizeof s.first.weight) && take(s.first.bias, sizeof s.first.bias);
        for (auto& d : s.deep)
            ok = ok && take(d.weight, sizeof d.weight) && take(d.bias, sizeof d.bias);
        ok = ok && take(s.out, sizeof s.out) && take(&s.bias, 4);
    }
    ok = ok && take(&n->policy, sizeof n->policy) && !size;
    return ok ? n : nullptr;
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
        std::vector<unsigned char> bytes(sizeof(Nets) + 1);
        bytes.resize(std::fread(bytes.data(), 1, bytes.size(), f));
        std::fclose(f);
        n = decode(bytes.data(), bytes.size());
    }
    if (n)
        std::atomic_store(&selected(), n);
    return bool(n);
}

NetsPtr nets() { return std::atomic_load(&selected()); }

Leaf::Leaf() :
    states(MAX_PLY + 2),
    ready(MAX_PLY + 2),
    seen(Seens) {}

// The armies are brought up to date in one step from the deepest ready ply
// above, however many moves lie between.
int Leaf::think(const Position& pos) {
    if (!ready[depth])
    {
        int j = depth - 1;
        while (j >= 0 && !ready[j])
            --j;
        weights->value.advance(states[depth], j < 0 ? nullptr : &states[j], pos);
        ready[depth] = 1;
    }
    return weights->value.evaluate(states[depth], pos, context);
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
    think(pos);
    weights->policy.logits(pos, context, moves, n, out);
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
