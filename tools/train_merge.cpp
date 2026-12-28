// SPDX-License-Identifier: GPL-3.0-or-later
// Merges selfplay streams (chessil's training mode, selfplay.cpp) from any
// number of connections into one stream on stdout, a whole game at a time.
// Listens on 127.0.0.1 only: remote workers reach it through SSH.
//
// Unfinished games (0xFFF6, the engine's option stop) go to the one connection on
// the finish port instead, an engine with the option finish; it sends them back
// whole on the main port. When it falls behind, the players wait.
//
// usage: train_merge [--port PORT (7070)] [--finish-port PORT] [--report SECONDS (600)] > stream
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <algorithm>
#include <mutex>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

std::mutex            outMutex;
std::atomic<uint64_t> games{0}, connections{0}, open{0}, bad{0};

using Game = std::vector<uint16_t>;
std::mutex              openMutex;
std::condition_variable openReady, openRoom;
std::deque<Game>        unfinished;
std::atomic<uint64_t>   handed{0};

int listen_on(int port) {
    const int s = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in a{};
    a.sin_family      = AF_INET;
    a.sin_port        = htons(uint16_t(port));
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (s < 0 || bind(s, reinterpret_cast<sockaddr*>(&a), sizeof a) || listen(s, 64))
    {
        perror("train_merge: listen");
        std::_Exit(2);
    }
    return s;
}

bool send_all(int fd, const Game& g) {
    for (size_t at = 0, n = 2 * g.size(); at < n;)
    {
        const ssize_t k = write(fd, reinterpret_cast<const char*>(g.data()) + at, n - at);
        if (k <= 0)
            return false;
        at += size_t(k);
    }
    return true;
}

void hand_over(int s) {
    for (;;)
    {
        const int fd = accept(s, nullptr, nullptr);
        if (fd < 0)
            continue;
        for (bool ok = true; ok;)
        {
            Game g;
            {
                std::unique_lock<std::mutex> hold(openMutex);
                openReady.wait(hold, [] { return !unfinished.empty(); });
                g = std::move(unfinished.front());
                unfinished.pop_front();
            }
            openRoom.notify_one();
            if ((ok = send_all(fd, g)))
                ++handed;
            else  // for the next connection
            {
                std::lock_guard<std::mutex> hold(openMutex);
                unfinished.push_front(std::move(g));
            }
        }
        close(fd);
    }
}

// A connection's bytes, read 64 KB at a time.
struct Reader {
    int    fd;
    char   buf[1 << 16];
    size_t at = 0, end = 0;
    // Exactly n bytes; false at the end of the connection.
    bool read_all(void* p, size_t n) {
        for (auto* b = static_cast<char*>(p); n;)
        {
            if (at == end)
            {
                const ssize_t k = read(fd, buf, sizeof buf);
                if (k <= 0)
                    return false;
                at = 0, end = size_t(k);
            }
            const size_t m = std::min(n, end - at);
            std::memcpy(b, buf + at, m);
            at += m, b += m, n -= m;
        }
        return true;
    }
};

void serve(int fd) {
    ++open;
    auto in       = std::make_unique<Reader>();
    in->fd        = fd;
    auto read_all = [&](int, void* p, size_t n) { return in->read_all(p, n); };
    // The stream starts after chessil's banner, at its magic.
    std::string seen;
    for (char c; seen.size() < (1 << 16) && read_all(fd, &c, 1);)
        if ((seen += c).size() >= 8 && !seen.compare(seen.size() - 8, 8, "CHSLSP1\n"))
            break;
    std::vector<uint16_t> game;
    auto take = [&](size_t n) {  // n more words into the game
        game.resize(game.size() + n);
        return read_all(fd, game.data() + game.size() - n, 2 * n);
    };
    for (uint16_t tag; seen.size() >= 8 && read_all(fd, &tag, 2);)
    {
        game.push_back(tag);
        bool ok;
        if (tag == 0xFFF0 || tag == 0xFFF2 || tag == 0xFFF3 || tag == 0xFFF5 || tag == 0xFFF6 || tag == 0xFFF7)
            ok = take(1);
        else if (tag == 0xFFF4)
            ok = take(1) && game.back() <= 256 && take(2 * size_t(game.back()));
        else if (tag == 0xFFF1)
            ok = take(3) && take(size_t(game[game.size() - 2]) + game.back());
        else
        {
            ++bad;
            break;  // not a selfplay stream: drop the connection
        }
        if (!ok)
            break;
        if (tag == 0xFFF0 && game.size() != 2)  // a game cut short: start again from this one
            game.erase(game.begin(), game.end() - 2);
        if (tag == 0xFFF6)
        {
            {
                std::unique_lock<std::mutex> hold(openMutex);
                openRoom.wait(hold, [] { return unfinished.size() < 4096; });
                unfinished.push_back(std::move(game));
            }
            openReady.notify_one();
            game.clear();
        }
        if (tag == 0xFFF3)
        {
            {
                std::lock_guard<std::mutex> hold(outMutex);
                if (fwrite(game.data(), 2, game.size(), stdout) != game.size() || fflush(stdout))
                    std::_Exit(3);  // the reader is gone
            }
            ++games;
            game.clear();
        }
    }
    close(fd);
    --open;
}

}  // namespace

int main(int argc, char** argv) {
    int port = 7070, finish = 0, report = 600;
    for (int i = 1; i + 1 < argc; i += 2)
        if (!strcmp(argv[i], "--port")) port = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--finish-port")) finish = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--report")) report = atoi(argv[i + 1]);
    signal(SIGPIPE, SIG_IGN);
    const int s = listen_on(port);
    if (finish)
        std::thread(hand_over, listen_on(finish)).detach();
    fwrite("CHSLSP1\n", 1, 8, stdout);
    fflush(stdout);
    std::thread([report] {
        for (auto t0 = std::chrono::steady_clock::now();;)
        {
            std::this_thread::sleep_for(std::chrono::seconds(report));
            size_t waiting;
            {
                std::lock_guard<std::mutex> hold(openMutex);
                waiting = unfinished.size();
            }
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            fprintf(stderr, "%.0f s: %llu games (%.1f/s), %llu connections open, %llu in all, %llu refused; %llu games handed over to finish, %zu waiting\n", sec,
                    (unsigned long long) games, games / sec, (unsigned long long) open,
                    (unsigned long long) connections, (unsigned long long) bad, (unsigned long long) handed, waiting);
        }
    }).detach();
    for (;;)
    {
        const int fd = accept(s, nullptr, nullptr);
        if (fd < 0)
            continue;
        ++connections;
        std::thread(serve, fd).detach();
    }
}
