// SPDX-License-Identifier: GPL-3.0-or-later
// Multi-threaded MCTS, adapted from Lc0's classic search: PUCT selection with
// FPU reduction, in-flight visit counts, proven-result propagation and tree
// reuse. Leaves are valued by an NNUE quiescence search instead of a network.
#ifndef SEARCH_H_INCLUDED
#define SEARCH_H_INCLUDED

#include <atomic>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "leaf.h"
#include "misc.h"
#include "evaluate.h"
#include "nnue/network.h"
#include "policy.h"
#include "position.h"
#include "syzygy/tbprobe.h"
#include "tree.h"

namespace Stockfish {

struct Limits {
    TimePoint         time[COLOR_NB]{}, inc[COLOR_NB]{}, movetime = 0, start = 0;
    int               movestogo = 0;
    u64               nodes     = 0;
    bool              infinite  = false;
    bool              ponder    = false;  // until ponderhit or stop
    bool              total     = false;  // nodes: the root's visits, a reused tree's included
    std::vector<Move> searchmoves;
};

class Engine {
   public:
    explicit Engine(int megabytes = 256);  // the hash
    ~Engine();

    void set_threads(int n);
    void set_hash(int megabytes);
    bool load_network(const std::string& directory, const std::string& file);
    void set_syzygy(const std::string& paths) { Tablebases::init(paths); }
    Tablebases::Options tbOptions;

    // Returns false on an illegal move or a bad FEN.
    bool set_position(const std::string& fen, const std::vector<std::string>& moves, bool chess960 = false);
    void play(Move m);  // goes on from the position with a legal move
    Position& position() { return game; }
    std::string trace_eval() { wait(); return Eval::trace(game, network); }  // as Stockfish prints it
    void      new_game();

    // Returns at once; prints bestmove when done. A ponder search runs from
    // the position before the last move (the predicted reply), so the tree
    // covers every reply, and reports and answers for the position after it.
    void go(const Limits& limits);
    void stop() { stopRequested = true; }
    void ponderhit() { ponderHitAt = now(), ponderHit = true; }
    void wait();                    // joins a finished or stopping search

    // Training mode (selfplay.cpp): searches the position, printing nothing, until
    // its root has `visits`, and returns the move `go` would answer.
    struct RootMove {
        Move move;
        u32  visits;
    };
    struct Report {
        std::vector<RootMove> moves;
        u64 playouts = 0, depthSum = 0;  // of this search; depthSum: their lengths in plies
        u64 valued = 0;                  // leaves the network valued; the others were known
        int deepest = 0, cuts = 0;       // cuts: times the full hash cost visited subtrees
    };
    Move search(u64 visits, Report& report);
    // Training mode: AlphaZero's exploration. Each new root's priors become
    // (1 - share) * prior + share * Dirichlet(alpha). Share 0: none.
    struct RootNoise {
        float           share = 0, alpha = 0.3f;
        std::mt19937_64 rng;
    } rootNoise;

    // Deterministic node-limited searches over fixed positions; prints a signature.
    void bench(int nodes);

   private:
    struct Worker;

    void select_networks();
    void run();
    void work(Worker& w);
    bool select(Worker& w);
    void evaluate_leaf(Worker& w, float& x, float& d);
    void backup(Worker& w, float x, float d);
    void prove_path(Worker& w);
    void report();
    void rebase();
    void move_tree_to(usize plies);
    void clear_tree();
    void noise_priors(float* priors, int count);
    void noise_root();
    bool open_ended() const { return limits.infinite || limits.ponder; }
    // The root's result is proven and no mate shorter than its own is left to look for.
    bool settled() {
        const Node& r = tree.root();
        return r.proven != UNPROVEN && !(r.proven == PROVEN_LOSS && r.state == EXPANDED && r.mate > 1 && r.mate < 255);
    }
    bool should_stop(TimePoint elapsed);
    u32  best_child(Node& node);
    u32  child_of(Node& node, Move m);
    Move best_move(Node& node);

    Eval::NNUE::Network                  network;
    Eval::NNUE::EvalFile                 evalFile;
    std::vector<std::unique_ptr<Worker>> workers;
    int                                  threadCount  = 1;
    bool                                 workersStale = true;  // network or thread count changed
    std::thread                          coordinator;
    Tree                                 tree;
    std::shared_ptr<const AstraWeights>  pair;
    std::shared_ptr<const astra63::MovePolicy> policy;
    bool                                 policySharesPair = false;
    int                                  cuts = 0;

    Position          game;
    // The tree's base is treeFen + treeLine, its root treeFen + rootLine.
    std::string       gameFen, treeFen;
    std::vector<Move> gameLine, treeLine, rootLine;
    Move              ponderMove = Move::none();

    Limits            limits;
    TimePoint         optimum = 0, maximum = 0;
    // Satisficing: the value each side's last move was expected to keep, from
    // its side, and the most visited root move with the time it took the lead.
    float             expectedQ[COLOR_NB]{2, 2};  // none yet
    Move              leader      = Move::none();
    double            playoutRate = 0;  // per ms, measured by the last search that ran 100 ms
    TimePoint         leaderSince = 0;
    std::vector<Move> rootFilter;
    int               tbCardinality = 0;
    Move              instantMove   = Move::none();

    std::atomic<bool> stopRequested{false}, stopWorkers{false}, treeFull{false}, ponderHit{false};
    TimePoint         ponderHitAt = 0;
    std::atomic<u64>  tbHits{0};
    u32               startVisits = 0;  // root visits when this search began
    // Playouts this search: every playout updates the root, so no counter of its own.
    u64 playouts() { return tree.root().n.load(std::memory_order_relaxed) - startVisits; }
    bool nodes_done() {
        return limits.nodes && (limits.total ? tree.root().n.load(std::memory_order_relaxed) : playouts()) >= limits.nodes;
    }
    bool              silent = false;
};

}  // namespace Stockfish

#endif
