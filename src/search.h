// SPDX-License-Identifier: GPL-3.0-or-later
// Multi-threaded MCTS, adapted from Lc0's classic search: PUCT selection with
// FPU reduction, in-flight visit counts, proven-result propagation and tree
// reuse. Leaves are valued by an NNUE quiescence search instead of a network.
#ifndef SEARCH_H_INCLUDED
#define SEARCH_H_INCLUDED

#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "leaf.h"
#include "misc.h"
#include "nnue/network.h"
#include "position.h"
#include "syzygy/tbprobe.h"
#include "tree.h"

namespace Stockfish {

struct Limits {
    TimePoint         time[COLOR_NB]{}, inc[COLOR_NB]{}, movetime = 0, start = 0;
    int               movestogo = 0;
    u64               nodes     = 0;
    bool              infinite  = false;
    std::vector<Move> searchmoves;
};

class Engine {
   public:
    Engine();
    ~Engine();

    void set_threads(int n);
    void set_hash(int megabytes);
    bool load_network(const std::string& directory, const std::string& file);
    void set_syzygy(const std::string& paths) { Tablebases::init(paths); }
    Tablebases::Options tbOptions;

    // Returns false on an illegal move or a bad FEN.
    bool set_position(const std::string& fen, const std::vector<std::string>& moves);
    Position& position() { return game; }
    void      new_game();

    void go(const Limits& limits);  // returns at once; prints bestmove when done
    void stop() { stopRequested = true; }
    void wait();                    // joins a finished or stopping search

    // Deterministic node-limited searches over fixed positions; prints a signature.
    void bench(int nodes);

   private:
    struct Worker;

    void run();
    void work(Worker& w);
    bool select(Worker& w);
    void evaluate_leaf(Worker& w, float& x, float& d);
    void backup(Worker& w, float x, float d);
    void prove_path(Worker& w);
    void report();
    bool should_stop(TimePoint elapsed);
    u32  best_child(Node& node);

    Eval::NNUE::Network                  network;
    Eval::NNUE::EvalFile                 evalFile;
    std::vector<std::unique_ptr<Worker>> workers;
    int                                  threadCount  = 1;
    bool                                 workersStale = true;  // network or thread count changed
    std::thread                          coordinator;
    Tree                                 tree;

    Position                 game;
    std::string              gameFen;
    std::vector<std::string> gameMoves;

    Limits            limits;
    TimePoint         optimum = 0, maximum = 0;
    std::vector<Move> rootFilter;
    int               tbCardinality = 0;
    Move              instantMove   = Move::none();

    std::atomic<bool> stopRequested{false}, stopWorkers{false}, treeFull{false};
    std::atomic<u64>  depthSum{0}, playouts{0}, tbHits{0};
    std::atomic<int>  selDepth{0};
    bool              silent = false;
};

}  // namespace Stockfish

#endif
