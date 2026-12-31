// Is a kept tree, topped up to the same number of root visits, the same search as a fresh one? usage: reuse_check SECONDS SEED TB
#include "../src/search.h"
#include "../src/movegen.h"
#include "../src/params.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
using namespace Stockfish;
using V = std::map<int, double>;
int main(int argc, char** argv) {
    const int seconds = std::atoi(argv[1]), sims = 800; const unsigned seed = std::atoi(argv[2]); const char* start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    for (auto& p : params) for (auto& [n, v] : std::map<std::string, int>{{"CPuct", 2500}, {"CPuctBase", 19652}, {"CPuctFactor", 2000}, {"FpuZero", 2}, {"Proofs", 0}, {"PolicyTemp", 100}, {"QSearchPlies", 0}}) if (n == p.name) p.value = v;
    if (!load_nets(std::getenv("NETS"))) return 1;
    enum { F, R, N1, N2, K, All }; std::vector<std::unique_ptr<Engine>> e; for (int i = 0; i < All; ++i) { e.push_back(std::make_unique<Engine>(32)); if (!i) e[0]->set_syzygy(argv[3]); e[i]->tbOptions.probeLimit = 5; if (i >= N1) e[i]->rootNoise = {.25f, .3f, std::mt19937_64(seed * 1000 + i)}; }
    std::mt19937_64 r(seed); long pos = 0, games = 0, same = 0, off = 0, noTree = 0, over = 0; double time[All]{}, tv[4]{}, top[4]{}, share[All]{}, ent[All]{}, moves[All]{}, kept = 0, away[All]{}; long done[All]{}, plays[All]{}; long bestSame[4]{}; std::map<int, long> diff;
    const auto t0 = std::chrono::steady_clock::now(); const auto past = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    while (past() < seconds) { for (auto& x : e) x->set_position(start, {}), x->new_game(); ++games;
        for (int ply = 0; ply < 512 && past() < seconds; ++ply) { Position& p = e[0]->position(); MoveList<ALL> l(p); if (!l.size() || p.is_draw(0) || popcount(p.pieces()) <= 2) break; Move move = l.begin()[0];
            if (l.size() > 1) { V v[All]; Engine::Report rep[All]; ++pos;
                int order[All]{F, R, N1, N2, K}; std::shuffle(order, order + All, r);
                for (int i : order) { if (i != R && i != K) e[i]->forget(); const auto a = std::chrono::steady_clock::now(); e[i]->search(sims + 1, rep[i]); time[i] += std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count(); double sum = 0, hi = 0; for (auto& m : rep[i].moves) v[i][m.move.raw()] = m.visits, sum += m.visits; over += sum > sims; for (auto& [m, x] : v[i]) x /= sum, hi = std::max(hi, x), ent[i] -= x > 0 ? x * std::log(x) : 0, moves[i] += x > 0; share[i] += hi; plays[i] += rep[i].playouts; }
                double d = 0; for (auto& [m, x] : v[F]) d += std::abs(x - v[R][m]); same += d < 1e-9; off += std::lround(d / 2 * sims); ++diff[d < 1e-9 ? 0 : d / 2 < .01 ? 1 : d / 2 < .05 ? 2 : 3];
                const auto best = [&](V& x) { return std::max_element(x.begin(), x.end(), [](auto& a, auto& b) { return a.second < b.second; })->first; };
                const std::pair<int, int> pr[4] = {{F, R}, {N1, N2}, {N1, K}, {N2, K}}; for (int k = 0; k < 4; ++k) { double s = 0; for (auto& [m, x] : v[pr[k].first]) s += std::abs(x - v[pr[k].second][m]); tv[k] += s / 2; bestSame[k] += best(v[pr[k].first]) == best(v[pr[k].second]); }
                for (int i : {R, N1, N2, K}) { double s = 0; for (auto& [m, x] : v[F]) s += std::abs(x - v[i][m]); away[i] += s / 2; }
                auto& c = v[N1]; if (ply < 30) { double u = std::uniform_real_distribution<double>(0, 1)(r); for (auto& [m, x] : c) if (x > 0) { move = Move(std::uint16_t(m)); if ((u -= x) <= 0) break; } } else move = Move(std::uint16_t(best(c))); }
            for (auto& x : e) x->play(move); } }
    const double n = pos; std::printf("%ld %ld %ld %ld %ld", pos, games, same, off, over); for (double x : time) std::printf(" %.6f", x); for (long x : plays) std::printf(" %ld", x); for (double x : tv) std::printf(" %.6f", x); for (long x : bestSame) std::printf(" %ld", x); for (double x : share) std::printf(" %.6f", x); for (double x : ent) std::printf(" %.6f", x); for (double x : moves) std::printf(" %.0f", x); for (double x : away) std::printf(" %.6f", x); for (int i = 0; i < 4; ++i) std::printf(" %ld", diff[i]); std::puts("");
}
