// SPDX-License-Identifier: GPL-3.0-or-later
// AlphaZero's search as its pseudocode has it (one simulation: select by Q + U, value the new position once with the network, back up),
// against the engine with AlphaZero's settings: the visits of every root move must agree. Here values go from 0 to 1, as in the pseudocode
// (1 - value for the other side, an unvisited move worth 0: lost); in the engine from -1 to 1, so its CPuct and CPuctFactor are doubled.
// usage: search_check [POSITIONS] [SIMS]
#include "../src/search.h"
#include "../src/movegen.h"
#include "../src/params.h"
#include "../src/attacks.h"
#include <cmath>
#include <cstdio>
#include <map>
using namespace Stockfish;
struct N { double w = 0; int n = 0; float prior = 0; Move move; std::vector<int> kids; bool open = false; };
struct Plain {
    std::vector<N> t; pivot::State state; pivot::Context ctx; std::shared_ptr<const Nets> net = nets(); bool ended = false; long tables = 0;
    double leaf(Position& p, int at, int ply) {  // for the side to move
        MoveList<ALL> l(p); if (!l.size()) { ended = true; return p.checkers() ? -1 : 0; } if (ply && (p.is_draw(0) || insufficient_material(p))) { ended = true; return 0; }
        if (ply && Tablebases::MaxCardinality && popcount(p.pieces()) <= 5 && !p.rule50_count() && !p.can_castle(ANY_CASTLING)) { Tablebases::ProbeState ok; const int w = Tablebases::probe_wdl(p, &ok); if (ok != Tablebases::FAIL) { ended = true, ++tables; return w > 1 ? 1 : w < -1 ? -1 : 0; } }
        if (!t[at].open) { int s[MAX_MOVES]; if (l.size() > 1) net->policy.alone(p, ctx, l.begin(), int(l.size()), s); else s[0] = 0; double top = -1e9, all = 0; for (int i = 0; i < int(l.size()); ++i) top = std::max(top, s[i] / 2048.); for (int i = 0; i < int(l.size()); ++i) all += std::exp(s[i] / 2048. - top); t[at].open = true; for (int i = 0; i < int(l.size()); ++i) { N c; c.move = l.begin()[i], c.prior = float(std::exp(s[i] / 2048. - top) / all); t[at].kids.push_back(int(t.size())), t.push_back(c); } }
        net->value.advance(state, nullptr, p); return std::tanh(net->value.evaluate(state, p, ctx) / 8192.);
    }
    void search(Position& p, int sims) { t.assign(1, N{}); for (int i = 0; i < sims; ++i) { std::vector<int> path{0}; int at = 0; while (t[at].open) { const double pb = (std::log((t[at].n + 19652. + 1) / 19652) + 1.25) * std::sqrt(double(t[at].n)); int best = -1; double top = -1e9; for (int k : t[at].kids) { const double s = pb * t[k].prior / (t[k].n + 1) + (t[k].n ? t[k].w / t[k].n : 0); if (s > top) top = s, best = k; } at = best, path.push_back(at), p.do_move(t[at].move); }
            double v = (leaf(p, at, int(path.size()) - 1) + 1) / 2; for (int k = int(path.size()) - 1; k >= 0; --k) { v = 1 - v; ++t[path[k]].n, t[path[k]].w += v; if (k) p.undo_move(t[path[k]].move); } } }
};
int main(int argc, char** argv) {
    const int count = argc > 1 ? std::atoi(argv[1]) : 200, sims = argc > 2 ? std::atoi(argv[2]) : 800;
    for (auto& p : params) for (auto& [n, v] : std::map<std::string, int>{{"CPuct", std::getenv("OLD") ? 1250 : 2500}, {"CPuctBase", 19652}, {"CPuctFactor", std::getenv("OLD") ? 1000 : 2000}, {"FpuZero", std::getenv("OLD") ? 1 : 2}, {"Proofs", 0}, {"PolicyTemp", 100}, {"QSearchPlies", 0}}) if (n == p.name) p.value = v;
    if (const char* f = std::getenv("NETS"); f && !load_nets(f)) return std::puts("cannot read the networks"), 1;
    std::mt19937_64 r(5); Engine e(64); long tables = 0; if (argc > 3) e.set_syzygy(argv[3]), e.tbOptions.probeLimit = 5; long moved = 0, visits = 0; int same = 0, compared = 0, ends = 0, worst = 0, wrong = 0;
    for (int i = 0; i < count; ++i) { const char* start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"; e.set_position(start, {}); e.new_game(); auto p = std::make_unique<Position>(); p->set(start, false); const int plies = int(r() % (argc > 3 ? 500 : 240)); bool over = false;
        for (int k = 0; k < plies; ++k) { MoveList<ALL> l(*p); if (l.size() < 2) { over = true; break; } const Move m = l.begin()[r() % l.size()]; p->do_move(m), e.play(m); } if (over || MoveList<ALL>(*p).size() < 2 || p->is_draw(0) || (argc > 3 && popcount(p->pieces()) <= 5)) continue;
        Engine::Report rep; const Move chosen = e.search(sims, rep); Plain a; a.search(*p, sims); ends += a.ended, tables += a.tables; ++compared; std::map<int, int> mine; for (int k : a.t[0].kids) mine[a.t[k].move.raw()] = a.t[k].n; int off = 0, top = 0; for (auto& m : rep.moves) top = std::max(top, mine[m.move.raw()]), off += std::abs(int(m.visits) - mine[m.move.raw()]), visits += m.visits; wrong += !off && mine[chosen.raw()] != top, moved += off / 2, same += !off, worst = std::max(worst, off / 2); }
    std::printf("%d positions, %d simulations: %d with every visit equal; %ld of %ld visits elsewhere, at most %d in one position; %d of them met finished games; move not the most visited: %d; answers from the tables: %ld\n", compared, sims, same, moved, visits, worst, ends, wrong, tables);
}
