// SPDX-License-Identifier: GPL-3.0-or-later
// Values for the NNUE trainer from chessil's selfplay stream (search.cpp,
// "Training mode"). Replays every playout and game, counts each position's
// results in a bounded memory (the least seen give way first, the longest
// unseen first among equals: repeat offenders stay), and writes each
// playout as a run of records whose targets are their positions' averaged
// results so far. Runs go to stdout through a bounded queue: when the trainer
// is behind, whole runs are dropped, so selfplay never waits (--wait 1: selfplay
// waits, and every run is trained).
//
// usage: train_dedup [--memory MB] [--queue MB] [--report SECONDS] [--check 0|1]
//                    [--standard-only 0|1] [--pending 0|1] [--wait 0|1] < stream > runs
//   --pending 1: marks (tb PENDING) the positions tables may answer: 7 men or fewer, no castling or en passant
// Output: per run, u32 n, then n Net::Record (net_record.h), in playing order.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../src/movegen.h"
#include "../src/position.h"
#include "../src/uci.h"
#include "net_record.h"
#include "train_stream.h"

using namespace Stockfish;

std::string UCIEngine::square(Square s) { return std::string{char('a' + file_of(s)), char('1' + rank_of(s))}; }

namespace {

constexpr int Ways = 4;  // entries per bucket

struct Entry {
    u64        key;
    Train::Pos pos;
    u32        seen;    // 0: empty
    u32        stamp;   // when last observed (observation count, wrapping)
    u32        wdl[3];  // results for the side to move: win, draw, loss
};

struct alignas(64) Bucket {
    Entry e[Ways];
};

std::unique_ptr<Bucket[]> table;
u64                       buckets = 0;
u64 positions = 0, inserted = 0, evicted = 0, playouts = 0, games = 0;
bool pending = false, waits = false;
u32 clock32 = 0;  // observations so far, for the entries' ages
std::atomic<u64> pushedRuns{0}, sentRuns{0}, sentPositions{0}, droppedRuns{0}, droppedPositions{0};

// One more observation of pos: the result for its side to move (+1, 0, -1).
// Returns its record, with the averaged results as the target.
Net::Record observe(const Position& pos, int result) {
    const u64 key = pos.key();
    Bucket&   b   = table[key & (buckets - 1)];
    Entry*    e   = nullptr;
    for (auto& x : b.e)
        if (x.seen && x.key == key)
            e = &x;
    if (!e)
    {
        e = &b.e[0];
        for (auto& x : b.e)
            if (x.seen < e->seen || (x.seen == e->seen && u32(clock32 - x.stamp) > u32(clock32 - e->stamp)))
                e = &x;
        evicted += e->seen != 0;
        std::memset(e, 0, sizeof(Entry));
        e->key = key;
        Train::encode(pos, e->pos);
        ++inserted;
    }
    ++e->seen;
    e->stamp = ++clock32;
    ++e->wdl[1 - result];
    ++positions;
    Net::Record r = Train::record(e->pos);
    // The key leaves out the 50-move counter: the record keeps this sighting's.
    r.stmRule50 = u8((r.stmRule50 & 0x80) | std::min(pos.rule50_count(), 127));
    const float n = float(e->seen);
    r.w           = u16(e->wdl[0] / n * 65535 + 0.5f);
    r.l           = u16(e->wdl[2] / n * 65535 + 0.5f);
    // Castling rights and the en passant file, in bytes the value trainer does not use otherwise (its option FACTS).
    r.result      = u8(e->pos.castle);
    r.pliesLeft   = u8(e->pos.castle >> 8);
    r.tb          = u8(1 | (e->pos.ep == 64 ? 0 : (e->pos.ep % 8 + 1) << 4));
    if (pending && popcount(pos.pieces()) <= 7 && !pos.can_castle(ANY_CASTLING) && pos.ep_square() == SQ_NONE)
        r.tb = Net::PENDING;
    return r;
}

// Runs waiting for the trainer, at most `limit` bytes.
std::mutex                            queueMutex;
std::condition_variable               queueReady, queueRoom;
std::deque<std::vector<Net::Record>> queue;
size_t                                queued = 0, limit = 256 << 20;

void push(std::vector<Net::Record>& run) {
    if (run.empty())
        return;
    const size_t bytes = run.size() * sizeof(Net::Record);
    {
        std::unique_lock<std::mutex> hold(queueMutex);
        if (waits)
            queueRoom.wait(hold, [&] { return queue.empty() || queued + bytes <= limit; });
        else if (queued + bytes > limit)
        {
            ++droppedRuns, droppedPositions += run.size();
            run.clear();
            return;
        }
        queued += bytes;
        queue.emplace_back(std::move(run));
        ++pushedRuns;
    }
    run.clear();
    queueReady.notify_one();
}

void send() {
    for (;;)
    {
        std::vector<Net::Record> run;
        {
            std::unique_lock<std::mutex> hold(queueMutex);
            queueReady.wait(hold, [] { return !queue.empty(); });
            run = std::move(queue.front());
            queue.pop_front();
            queued -= run.size() * sizeof(Net::Record);
        }
        queueRoom.notify_one();
        const u32 n = u32(run.size());
        if (fwrite(&n, 4, 1, stdout) != 1 || fwrite(run.data(), sizeof(Net::Record), n, stdout) != n)
            std::_Exit(3);  // the trainer is gone
        ++sentRuns, sentPositions += n;
    }
}

bool read(void* p, size_t n) { return fread(p, 1, n, stdin) == n; }

}  // namespace

int main(int argc, char** argv) {
    size_t mb = 1024;
    int    report = 600;
    bool   check  = false, standardOnly = false;
    for (int i = 1; i + 1 < argc; i += 2)
        if (!strcmp(argv[i], "--memory")) mb = atol(argv[i + 1]);
        else if (!strcmp(argv[i], "--queue")) limit = size_t(atol(argv[i + 1])) << 20;
        else if (!strcmp(argv[i], "--pending")) pending = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--wait")) waits = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--report")) report = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--check")) check = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--standard-only")) standardOnly = atoi(argv[i + 1]);  // skip Chess960 games
    buckets = 1;
    while (buckets * 2 * sizeof(Bucket) <= mb << 20)
        buckets *= 2;
    table.reset(new Bucket[buckets]());  // zeroed (seen 0: empty) and resident from the start: memory fixed
    fprintf(stderr, "memory: %llu positions in %zu MB\n", (unsigned long long) (buckets * Ways),
            size_t(buckets * sizeof(Bucket) >> 20));

    // The stream starts after chessil's banner, at its magic.
    for (std::string seen; seen.size() < 8 || seen.compare(seen.size() - 8, 8, "CHSLSP1\n");)
    {
        const int c = getchar();
        if (c == EOF)
            return 2;
        seen += char(c);
    }
    std::thread(send).detach();
    const auto t0 = std::chrono::steady_clock::now();
    auto       next = t0 + std::chrono::seconds(report);

    auto game = std::make_unique<Position>(), line = std::make_unique<Position>();
    const std::string start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    std::string       first = start, fen = start;  // the game's start, and its current position
    bool              frc   = false, skip = false;
    size_t            from = 0;  // of this game, the first position its result is learned for
    std::vector<Move> played;  // this game's moves, observed with its result at the end
    u16               white = 518;  // the game's start position number (white's back rank)
    game->set(start, false);
    std::vector<u16>         moves;
    std::vector<Net::Record> run;
    for (u16 tag; read(&tag, 2);)
    {
        if (tag == 0xFFF0)  // new game, from Chess960 start position `number`
        {
            u16 number;
            if (!read(&number, 2)) break;
            frc   = number != 518;
            skip  = standardOnly && frc;
            first = frc ? Train::chess960_fen(number) : start;
            game->set(first, frc), fen = first, played.clear(), from = 0;
            white = number;
        }
        else if (tag == 0xFFF5)  // double Chess960: black's back rank
        {
            u16 number;
            if (!read(&number, 2)) break;
            frc = true, skip = standardOnly;
            first = Train::chess960_fen(white, number);
            game->set(first, true), fen = first;
        }
        else if (tag == 0xFFF2)  // a game move
        {
            u16 m;
            if (!read(&m, 2)) break;
            if (check && !MoveList<ALL>(*game).contains(Move(m)))
            {
                fprintf(stderr, "illegal game move %04x in %s\n", m, game->fen().c_str());
                return 6;
            }
            played.push_back(Move(m));
            game->do_move(Move(m));
            fen = game->fen();
        }
        else if (tag == 0xFFF7)  // the last move was a random blunder: the result is no word on what came before
        {
            u16 zero;
            if (!read(&zero, 2)) break;
            from = played.size();
        }
        else if (tag == 0xFFF4)  // root visits: for the policy, not here
        {
            u16 n;
            if (!read(&n, 2)) break;
            moves.resize(2 * n);
            if (n && !read(moves.data(), 4 * n)) break;
        }
        else if (tag == 0xFFF3)  // the game's end: its positions with the game's result
        {
            u16 r;
            if (!read(&r, 2)) break;
            ++games;
            if (skip) continue;
            const int white = int(r) - 1;
            line->set(first, frc);
            for (size_t i = 0; i < played.size(); ++i)
            {
                const Move m = played[i];
                if (i >= from)
                    run.push_back(observe(*line, line->side_to_move() == WHITE ? white : -white));
                line->do_move(m);
            }
            run.push_back(observe(*line, line->side_to_move() == WHITE ? white : -white));
            push(run);
        }
        else if (tag == 0xFFF1)  // a playout from the game's position
        {
            u16 h[3];
            if (!read(h, 6)) break;
            const int white = int(h[0]) - 1, n = h[1] + h[2];
            moves.resize(n);
            if (n && !read(moves.data(), 2 * n)) break;
            ++playouts;
            if (skip) continue;
            line->set(fen, frc);
            for (int i = 0; i < n; ++i)
            {
                if (check && !MoveList<ALL>(*line).contains(Move(moves[i])))
                {
                    fprintf(stderr, "illegal move %d of playout %llu: %04x in %s\n", i,
                            (unsigned long long) playouts, moves[i], line->fen().c_str());
                    return 5;
                }
                run.push_back(observe(*line, line->side_to_move() == WHITE ? white : -white));
                line->do_move(Move(moves[i]));
            }
            run.push_back(observe(*line, line->side_to_move() == WHITE ? white : -white));
            push(run);
        }
        else
        {
            fprintf(stderr, "bad record tag %04x\n", tag);
            return 4;
        }
        if ((playouts & 1023) == 0 && std::chrono::steady_clock::now() >= next)
        {
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            fprintf(stderr,
                    "%.0f s: %llu games, %llu playouts, %llu positions (%.0f/s), %llu kept, %llu evicted; "
                    "trained %llu positions (%.1f%%), dropped %llu\n",
                    s, (unsigned long long) games, (unsigned long long) playouts, (unsigned long long) positions,
                    positions / s, (unsigned long long) inserted, (unsigned long long) evicted,
                    (unsigned long long) sentPositions.load(), 100.0 * sentPositions / std::max<u64>(1, positions),
                    (unsigned long long) droppedPositions.load());
            next += std::chrono::seconds(report);
        }
    }
    fprintf(stderr, "stream ended\n");
    // Let the queue drain, then stop without destructors under the sender.
    while (sentRuns < pushedRuns)
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    fflush(stdout);
    std::_Exit(0);
}
