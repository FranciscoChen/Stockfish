// SPDX-License-Identifier: GPL-3.0-or-later
// Training mode: the playing engine plays itself and streams the games to the
// trainers. The search, tree, evaluation and options are the engine's own; here
// are only the games: start positions, simulations per move, results, records.
//
// Stream on stdout: the 8 bytes "CHSLSP1\n", then records of little-endian
// 16-bit words, moves as Move::raw(), results for white + 1 (0 loss, 1 draw, 2 win):
//   0xFFF0 number                        a new game from Chess960 start position
//                                        `number` (518: the standard start)
//   0xFFF5 number                        right after 0xFFF0 in double Chess960:
//                                        black's back rank from start position `number`
//   0xFFF4 n (move weight) x n           the improved policy before a game move,
//                                        weights summing to about 65535
//                                        (absent when the move was forced)
//   0xFFF2 move                          the move played in the game
//   0xFFF3 result                        the game's end
// A game's records are written together; a reader replays the game from its moves.
#include "selfplay.h"

#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include "../tools/train_stream.h"
#include "leaf.h"
#include "movegen.h"
#include "policy.h"
#include "search.h"

namespace Stockfish {

namespace {

// The game's result for the side to move if it is decided (-1 lost, 0 drawn,
// 1 won), else 2: by the rules, or exactly by Syzygy (WDL, and DTZ for the
// 50-move rule: a won position converts only if |dtz| + rule50 <= 100).
int terminal(Position& p, int legal, int men) {
    if (!legal)
        return p.checkers() ? -1 : 0;
    if (p.is_draw(0) || insufficient_material(p))
        return 0;
    if (popcount(p.pieces()) > std::min(men, Tablebases::MaxCardinality) || p.can_castle(ANY_CASTLING))
        return 2;
    Tablebases::ProbeState state;
    const Tablebases::WDLScore wdl = Tablebases::probe_wdl(p, &state);
    if (state == Tablebases::FAIL)
        return 2;
    if (wdl != Tablebases::WDLWin && wdl != Tablebases::WDLLoss)
        return 0;  // drawn, or won or lost only beyond the 50-move rule
    const int sign = wdl == Tablebases::WDLWin ? 1 : -1;
    if (!p.rule50_count())
        return sign;
    const int dtz = Tablebases::probe_dtz(p, &state);
    if (state == Tablebases::FAIL)
        return 2;
    return std::abs(dtz) + p.rule50_count() <= 100 ? sign : 0;
}

// Plays one game on the engine; returns its records.
std::vector<u16> play(Engine& engine, const SelfPlayConfig& config, std::mt19937_64& rng, Engine::Report& total) {
    auto start = [&] { return std::uniform_int_distribution<int>(0, 959)(rng); };
    const bool frc    = std::uniform_int_distribution<int>(0, 99)(rng) < config.frcPct;
    const int  number = frc ? start() : 518, numberB = frc ? start() : 518;  // white's, black's
    std::vector<u16> out{0xFFF0, u16(number)};
    if (numberB != number)
        out.insert(out.end(), {0xFFF5, u16(numberB)});
    engine.set_position(Train::chess960_fen(number, numberB), {}, true);
    engine.new_game();

    Position& pos = engine.position();
    int       result;  // for the side to move at the end
    for (;;)
    {
        Move      list[MAX_MOVES];
        const int n = int(generate<ALL>(pos, list) - list);
        if ((result = terminal(pos, n, config.men)) != 2)
            break;
        Move move = list[0];
        if (n > 1)
        {
            Engine::Report r;
            move = engine.search(u64(std::max(2, config.sims)), r);
            total.playouts += r.playouts, total.depthSum += r.depthSum, total.valued += r.valued, total.cuts += r.cuts;
            total.deepest = std::max(total.deepest, r.deepest);
            u64 sum = 0;
            for (const auto& m : r.moves)
                sum += m.visits;
            out.insert(out.end(), {0xFFF4, u16(r.moves.size())});
            for (const auto& m : r.moves)
                out.insert(out.end(), {m.move.raw(), u16(std::lround(65535.0 * m.visits / sum))});
        }
        out.insert(out.end(), {0xFFF2, move.raw()});
        engine.play(move);
    }
    const int white = pos.side_to_move() == WHITE ? result : -result;
    out.insert(out.end(), {0xFFF3, u16(white + 1)});
    return out;
}

// True when the file changed since the time held, which is updated.
bool changed(const std::string& file, time_t& time) {
    struct stat sb;
    if (file.empty() || stat(file.c_str(), &sb) || sb.st_mtime == time)
        return false;
    time = sb.st_mtime;
    return true;
}

}  // namespace

void selfplay(const SelfPlayConfig& config) {
    std::fwrite("CHSLSP1\n", 1, 8, stdout);
    std::mutex       outMutex, loadMutex;
    time_t           policyTime = 0, headTime = 0, netTime = 0;
    std::atomic<u64> games{0};
    auto reload = [&] {  // the policy table and the pair, when their files changed
        std::lock_guard<std::mutex> hold(loadMutex);
        if (changed(config.policyFile, policyTime))
            std::cerr << "info string game " << games
                      << (load_policy_table(config.policyFile) ? ": policy loaded from " : ": policy unreadable: ")
                      << config.policyFile << std::endl;
        if (changed(config.astraPolicyFile, headTime))
            std::cerr << "info string game " << games
                      << (load_astra_policy(config.astraPolicyFile) ? ": Astra policy loaded from "
                                                                  : ": Astra policy unreadable: ")
                      << config.astraPolicyFile << std::endl;
        if (changed(config.netFile, netTime))
            std::cerr << "info string game " << games
                      << (load_astra(config.netFile) ? ": network loaded from " : ": network unreadable: ")
                      << config.netFile << std::endl;
    };
    std::vector<std::thread> threads;
    for (int t = 0; t < config.threads; ++t)
        threads.emplace_back([&, t] {
            std::mt19937_64 rng(config.seed * 0x9E3779B97F4A7C15ull + t);
            auto            engine = std::make_unique<Engine>(std::max(1, config.hashMB / config.threads));
            engine->tbOptions      = config.tbOptions;
            engine->rootNoise      = {config.noise / 100.0f, config.alpha / 100.0f, std::mt19937_64(~config.seed * 0x9E3779B97F4A7C15ull + t)};
            for (u64 g; (g = games++) < config.games || !config.games;)
            {
                reload();
                Engine::Report         r;
                const std::vector<u16> out = play(*engine, config, rng, r);
                std::lock_guard<std::mutex> hold(outMutex);
                std::fwrite(out.data(), 2, out.size(), stdout);
                std::fflush(stdout);
                std::cerr << "info string game " << g << ": simulations' depth mean "
                          << double(r.depthSum) / std::max<u64>(1, r.playouts) << " max " << r.deepest
                          << ", " << r.playouts << " simulations, " << r.valued << " new positions, hash pruned " << r.cuts << " times" << std::endl;
            }
        });
    for (auto& th : threads)
        th.join();
}

}  // namespace Stockfish
