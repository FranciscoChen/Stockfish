// SPDX-License-Identifier: GPL-3.0-or-later
// Policy samples for policy_stream from chessil's selfplay stream: each game
// position its search ran on, with the search's root visits (the most visited
// Train::Moves). Searches are few, so the latest are kept in a ring and
// replayed, each at most `reuse` times on average. With --reuse 0 every search
// is sent exactly once, shuffled through the ring; a slow trainer makes the
// stream wait, and nothing is lost.
//
// With --winners 1 only the searches of the side that won its game are kept, so
// the policy, like the value, learns from game results alone.
//
// usage: policy_feed [--ring SAMPLES] [--reuse R] [--winners 0|1] < stream > samples
// Output: Train::PolicySample (train_stream.h), back to back.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "../src/position.h"
#include "../src/uci.h"
#include "train_stream.h"

using namespace Stockfish;

std::string UCIEngine::square(Square s) { return std::string{char('a' + file_of(s)), char('1' + rank_of(s))}; }

namespace {

std::vector<Train::PolicySample> ring;
std::atomic<u64>                 added{0}, sent{0};
std::mutex                       ringMutex;
double                           reuse = 4;

void send() {
    std::mt19937_64                  rng(2);
    std::vector<Train::PolicySample> batch(256);
    for (;;)
    {
        while (sent + batch.size() > reuse * added)
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        {
            std::lock_guard<std::mutex> hold(ringMutex);
            const u64 n = std::min<u64>(added, ring.size());
            for (auto& s : batch)
                s = ring[rng() % n];
        }
        if (fwrite(batch.data(), sizeof(Train::PolicySample), batch.size(), stdout) != batch.size())
            std::_Exit(3);
        fflush(stdout);
        sent += batch.size();
    }
}

bool read(void* p, size_t n) { return fread(p, 1, n, stdin) == n; }

}  // namespace

int main(int argc, char** argv) {
    size_t size    = 500000;
    bool   winners = false;
    int    one     = 1;
    for (int i = 1; i + 1 < argc; i += 2)
        if (!strcmp(argv[i], "--ring")) size = atol(argv[i + 1]);
        else if (!strcmp(argv[i], "--reuse")) reuse = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--keep")) one = atoi(argv[i + 1]);  // one search in this many, at random
        else if (!strcmp(argv[i], "--winners")) winners = atoi(argv[i + 1]);
    ring.resize(size);
    for (std::string seen; seen.size() < 8 || seen.compare(seen.size() - 8, 8, "CHSLSP1\n");)
    {
        const int c = getchar();
        if (c == EOF)
            return 2;
        seen += char(c);
    }
    if (reuse > 0)
        std::thread(send).detach();
    auto              game  = std::make_unique<Position>();
    const std::string start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    game->set(start, false);
    std::vector<u16> words;
    std::vector<Train::PolicySample> played;  // this game's searches, until its result is known
    std::mt19937_64 rng(std::random_device{}());
    auto write = [](const Train::PolicySample& s) {
        if (fwrite(&s, sizeof s, 1, stdout) != 1)
            std::_Exit(3);
    };
    auto keep = [&](const Train::PolicySample& s) {
        if (one > 1 && rng() % one)
            return;
        if (reuse <= 0)  // takes a random place; the search it held goes out
        {
            auto& place = ring[added < ring.size() ? added.load() : rng() % ring.size()];
            if (added >= ring.size())
                write(place), ++sent;
            place = s;
            ++added;
            return;
        }
        std::lock_guard<std::mutex> hold(ringMutex);
        ring[added % ring.size()] = s;
        ++added;
    };
    u16              white = 518;  // the game's start position number (white's back rank)
    for (u16 tag; read(&tag, 2);)
    {
        u16 x;
        if (tag == 0xFFF0)  // new game, from Chess960 start position `number`
        {
            if (!read(&x, 2)) break;
            game->set(x != 518 ? Train::chess960_fen(x) : start, x != 518);
            white = x;
            played.clear();
        }
        else if (tag == 0xFFF5)  // double Chess960: black's back rank
        {
            if (!read(&x, 2)) break;
            game->set(Train::chess960_fen(white, x), true);
        }
        else if (tag == 0xFFF2)  // a game move
        {
            if (!read(&x, 2)) break;
            game->do_move(Move(x));
        }
        else if (tag == 0xFFF3)  // the game's end: x is white's result, 0 lost, 1 drawn, 2 won
        {
            if (!read(&x, 2)) break;
            for (const auto& s : played)
                if (x != 1 && (s.pos.stmRule50 >> 7 ? BLACK : WHITE) == (x == 2 ? WHITE : BLACK))
                    keep(s);
            played.clear();
        }
        else if (tag == 0xFFF7)  // a blunder mark: for the value
        {
            if (!read(&x, 2)) break;
        }
        else if (tag == 0xFFF1)  // a playout: not for the policy
        {
            u16 h[3];
            if (!read(h, 6)) break;
            words.resize(h[1] + h[2]);
            if (!words.empty() && !read(words.data(), 2 * words.size())) break;
        }
        else if (tag == 0xFFF4)  // the search's root visits before the next game move
        {
            u16 n;
            if (!read(&n, 2) || n > 256) break;
            words.resize(2 * n);
            if (n && !read(words.data(), 4 * n)) break;
            Train::PolicySample s{};
            Train::encode(*game, s.pos);
            std::vector<std::pair<u16, u16>> v;  // visits, move: the most visited first
            for (int i = 0; i < n; ++i)
                v.push_back({words[2 * i + 1], words[2 * i]});
            std::sort(v.rbegin(), v.rend());
            for (int i = 0; i < std::min<int>(n, Train::Moves); ++i)
                s.move[i] = v[i].second, s.count[i] = v[i].first;
            if (winners)
                played.push_back(s);
            else
                keep(s);
        }
        else
        {
            fprintf(stderr, "bad record tag %04x\n", tag);
            return 4;
        }
    }
    fprintf(stderr, "stream ended: %llu searches\n", (unsigned long long) added.load());
    if (reuse <= 0)
    {
        const size_t left = std::min<u64>(added, ring.size());
        std::shuffle(ring.begin(), ring.begin() + left, rng);
        for (size_t i = 0; i < left; ++i)
            write(ring[i]);
        fflush(stdout);
        std::_Exit(0);
    }
    while (sent + 256 <= reuse * added)  // the batches still due
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    std::_Exit(0);
}
