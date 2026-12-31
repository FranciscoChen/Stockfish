// SPDX-License-Identifier: GPL-3.0-or-later
// From src (bash):
// g++ -std=c++17 -O3 -march=native -DNDEBUG -DIS_64BIT -DUSE_POPCNT -pthread ../tools/tb_bench.cpp {attacks,bitboard,memory,misc,movegen,position,syzygy/tbprobe}.cpp -o /tmp/tb_bench
// tb_bench SYZYGY_PATH wdl|dtz|root [REPEATS=1] [BATCH=16] < positions.fen
// Supply one legal 2-7 man FEN per line, without castling rights. Use one
// sweep for fresh positions, or e.g. 100 1 to measure immediate reuse.
// Each run includes first mappings in its probe time.
// Compare signatures between builds with identical input and arguments.
// With just the 35 standard three- and four-piece WDL/DTZ pairs,
// default arguments and tools/tb_bench.fen, the original signatures are
// wdl 10094879567196503302, dtz 11188717181764755299, root 2268432741072725369.
// This includes legal en passant vs the same board without it, promotions,
// mate, stalemate, the 50-move boundary and an only-capture five-piece probe.
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "../src/movegen.h"
#include "../src/position.h"
#include "../src/rootmove.h"
#include "../src/syzygy/tbprobe.h"
#include "../src/uci.h"

using namespace Stockfish;
using namespace Stockfish::Tablebases;
using Clock = std::chrono::steady_clock;

std::string UCIEngine::square(Square s) { return std::string{char('a' + file_of(s)), char('1' + rank_of(s))}; }

struct Sample {
    Position          pos;
    Search::RootMoves legal, ranked;
    Config            config;
};

struct Stats {
    Clock::duration elapsed{};
    u64             hits = 0, signature = 14695981039346656037ULL;

    void add(int v) { signature = (signature ^ u32(v)) * 1099511628211ULL; }

    void report(const char* name, u64 calls) const {
        std::cout << name << ' ' << std::chrono::duration<double, std::nano>(elapsed).count() / calls
                  << " ns/call, " << hits << '/' << calls << " hits, signature " << signature << '\n';
    }
};

int main(int argc, char** argv) {
    const std::string mode = argc > 2 ? argv[2] : "";
    const int repeats = argc > 3 ? std::atoi(argv[3]) : 1, batch = argc > 4 ? std::atoi(argv[4]) : 16;
    if ((mode != "wdl" && mode != "dtz" && mode != "root") || argc > 5 || repeats < 1 || batch < 1)
        return std::cerr << "usage: tb_bench SYZYGY_PATH wdl|dtz|root [REPEATS] [BATCH] < positions.fen\n", 1;
    const auto start = Clock::now();
    Tablebases::init(argv[1]);
    std::cout << "init " << std::chrono::duration<double, std::milli>(Clock::now() - start).count() << " ms\n";

    Stats stats;
    std::vector<Sample> samples(batch);
    std::string fen;
    u64 total = 0;
    for (;;)
    {
        int n = 0;
        while (n < batch && std::getline(std::cin, fen))
        {
            auto& s = samples[n++];
            Position& p = s.pos;
            if (p.set(fen, false) || p.count<ALL_PIECES>() > 7 || p.can_castle(ANY_CASTLING)
                || (p.attackers_to(p.square<KING>(~p.side_to_move())) & p.pieces(p.side_to_move())))
                return std::cerr << "Invalid tablebase position on line " << total + n << ": " << fen << '\n', 1;
            if (mode == "root")
            {
                s.legal.clear();
                for (Move m : MoveList<ALL>(p))
                    s.legal.emplace_back(m);
            }
        }
        if (!n)
            break;
        total += n;

        auto measure = [&](auto probe) {
            const auto t = Clock::now();
            for (int r = 0; r < repeats; ++r)
                for (int i = 0; i < n; ++i)
                {
                    ProbeState state;
                    stats.add(probe(samples[i].pos, &state));
                    stats.add(state);
                    stats.hits += state != FAIL;
                }
            stats.elapsed += Clock::now() - t;
        };
        if (mode != "root")
        {
            if (mode == "wdl")
                measure([](Position& p, ProbeState* state) { return probe_wdl(p, state); });
            else
                measure(probe_dtz);
            continue;
        }

        for (int r = 0; r < repeats; ++r)
        {
            // Ranking sorts in place. Restore the original order before each sweep.
            for (int i = 0; i < n; ++i)
                samples[i].ranked = samples[i].legal;
            const auto t = Clock::now();
            for (int i = 0; i < n; ++i)
            {
                auto& s = samples[i];
                s.config = rank_root_moves({}, s.pos, s.ranked, true);
            }
            stats.elapsed += Clock::now() - t;
            for (int i = 0; i < n; ++i)
            {
                const auto& s = samples[i];
                stats.hits += s.config.rootInTB;
                stats.add(s.config.rootInTB);
                stats.add(s.config.cardinality);
                stats.add(s.config.useRule50);
                stats.add(s.config.probeDepth);
                stats.add(int(s.ranked.size()));
                for (const auto& m : s.ranked)
                {
                    stats.add(m.pv[0].raw());
                    stats.add(m.tbRank);
                    stats.add(m.tbScore);
                }
            }
        }
    }
    if (!total)
        return std::cerr << "No positions supplied\n", 1;
    stats.report(mode.c_str(), total * repeats);
}
