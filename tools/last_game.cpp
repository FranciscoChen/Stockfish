// SPDX-License-Identifier: GPL-3.0-or-later
// Shows the latest selfplay game: reads train_merge's stream and, once a second at most,
// replaces FILE with the newest finished game as one line of JSON (for the site's admin page).
//
// usage: last_game FILE < stream          (FILE in /dev/shm: nothing reaches the disk)
//   {"finished":UNIX_MS,"result":"1-0","reason":"Checkmate","fen":"...","moves":["e2e4",...]}
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "../src/movegen.h"
#include "../src/position.h"
#include "../src/uci.h"
#include "train_stream.h"

using namespace Stockfish;

std::string UCIEngine::square(Square s) { return std::string{char('a' + file_of(s)), char('1' + rank_of(s))}; }

namespace {

struct Game {
    u16              white = 518, black = 518, result = 1;  // white's: 0 lost, 1 drawn, 2 won
    std::vector<u16> moves;
};

void write(const Game& g, const std::string& file, long long ms) {
    const bool        frc = g.white != 518 || g.black != 518;
    const std::string fen = frc ? Train::chess960_fen(g.white, g.black) : "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    auto pos = std::make_unique<Position>();
    pos->set(fen, frc);
    std::string moves;
    for (u16 raw : g.moves)
    {
        const Move m(raw);
        Square     to = m.to_sq();
        if (m.type_of() == CASTLING && !frc)
            to = make_square(to > m.from_sq() ? FILE_G : FILE_C, rank_of(m.from_sq()));
        moves += (moves.empty() ? "\"" : ",\"") + UCIEngine::square(m.from_sq()) + UCIEngine::square(to);
        if (m.type_of() == PROMOTION)
            moves += " pnbrqk"[m.promotion_type()];
        moves += '"';
        pos->do_move(m);
    }
    const char* reason = !MoveList<ALL>(*pos).size() ? (pos->checkers() ? "Checkmate" : "Stalemate")
                       : g.result != 1              ? "Tablebase"
                       : pos->rule50_count() > 99   ? "50-move rule"
                       : pos->is_draw(0)            ? "Threefold repetition"
                                                    : "Insufficient material";
    FILE* f = fopen((file + ".new").c_str(), "w");
    if (!f)
        return;
    fprintf(f, "{\"finished\":%lld,\"result\":\"%s\",\"reason\":\"%s\",\"fen\":\"%s\",\"moves\":[%s]}\n", ms,
            g.result == 2 ? "1-0" : g.result ? "1/2-1/2" : "0-1", reason, fen.c_str(), moves.c_str());
    if (!fclose(f))
        rename((file + ".new").c_str(), file.c_str());
}

bool read(void* p, size_t n) { return fread(p, 1, n, stdin) == n; }

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2)
        return 1;
    for (std::string seen; seen.size() < 8 || seen.compare(seen.size() - 8, 8, "CHSLSP1\n");)
    {
        const int c = getchar();
        if (c == EOF)
            return 2;
        seen += char(c);
    }
    Game      game;
    long long last = 0;
    u16       skip[512];
    for (u16 tag, x; read(&tag, 2) && read(&x, 2);)
        if (tag == 0xFFF0)
            game = Game{x, x, 1, {}};
        else if (tag == 0xFFF5)
            game.black = x;
        else if (tag == 0xFFF2)
            game.moves.push_back(x);
        else if (tag == 0xFFF4)
        {
            if (x > 256 || !read(skip, 4 * size_t(x)))
                return 3;
        }
        else if (tag == 0xFFF3)
        {
            game.result        = x;
            const long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::system_clock::now().time_since_epoch()).count();
            if (ms - last >= 1000)
                write(game, argv[1], last = ms);
        }
        else if (tag != 0xFFF7)
            return 4;
}
