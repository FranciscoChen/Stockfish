// SPDX-License-Identifier: GPL-3.0-or-later
// Selfplay games are played on from five men: every move there must keep the tables' result, and the game must end with it. usage: ending_check GAMES SYZYGY
#include "../../piv/pivot/replay.h"
#include "syzygy/tbprobe.h"
#include <map>
using namespace Stockfish;
int main(int, char** a) {
    Tablebases::init(a[2]); replay::Buffer b(100000); std::atomic<uint64_t> bad{0}; replay::read_games(std::fopen(a[1], "rb"), b, bad); const size_t n = b.size().held; std::map<const replay::Game*, replay::Held> all; std::vector<replay::Draw> d; std::mt19937_64 r(1);
    for (int i = 0; i < 1000 && all.size() < n; ++i) { b.draw(d, 4096, r); for (auto& x : d) all[x.game.get()] = x.game; }
    int games = 0, wrong = 0, limit = 0; long moves = 0, bad_moves = 0, one = 0, clocked = 0; for (auto& [g, held] : all) { Position p; p.set(replay::Start, false); int known = 2, first = 0; const uint8_t* at = g->data.data() + 2 * g->plies;
        for (int i = 0; i < g->plies; ++i) { const int own = p.side_to_move() == WHITE ? 1 : -1; Tablebases::ProbeState ok; const auto value = [&] { const int w = Tablebases::probe_wdl(p, &ok); return w > 1 ? 1 : w < -1 ? -1 : 0; };
            if (popcount(p.pieces()) <= 5 && !p.can_castle(ANY_CASTLING)) { if (known == 2 && !p.rule50_count()) known = own * value(), first = Tablebases::probe_wdl(p, &ok); if (known != 2) ++moves, one += *at == 1; } at += 1 + 3 * size_t(*at); p.do_move(g->move(i));
            if (known != 2 && MoveList<ALL>(p).size() && !p.is_draw(0) && popcount(p.pieces()) > 2) { const bool off = (p.side_to_move() == WHITE ? 1 : -1) * value() != known; bad_moves += off; if (off && !known && first != 0 && std::abs(first) == 1) ++clocked; } }
        if (known == 2) continue; ++games; if (known != g->white) ++(g->plies >= 512 ? limit : wrong); }
    std::printf("%zu of %zu games, %llu refused: %d reached five men, %d with another result than the tables', %d more cut at 512; %ld moves played there, %ld with one best move, %ld with another table value after them, %ld of those in games won only without the 50-move rule\n", all.size(), n, (unsigned long long) bad.load(), games, wrong, limit, moves, one, bad_moves, clocked);
}
