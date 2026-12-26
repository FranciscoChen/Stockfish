// SPDX-License-Identifier: GPL-3.0-or-later
// Selection, backup and proof propagation adapt Lc0's classic search
// (src/search/classic/search.cc); time management combines Stockfish's
// optimum/maximum budget with Lc0's smart pruning.
#include "search.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>

#include "astra/move_policy.h"
#include "movegen.h"
#include "params.h"
#include "rootmove.h"
#include "uci.h"

#if defined(__x86_64__)
    #include <immintrin.h>
#endif

namespace Stockfish {

namespace {

constexpr int         MaxTreeDepth = MAX_PLY - 40;  // leaves room for quiescence plies
constexpr double      PruneKeep    = 0.85;           // share of the hash a full tree is pruned to
constexpr const char* StartFEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

void lock(Node& n) {
    while (n.lock.exchange(true, std::memory_order_acquire))
#if defined(__x86_64__)
        _mm_pause();
#else
        ;
#endif
}
void unlock(Node& n) { n.lock.store(false, std::memory_order_release); }

// The Astra pair's own scale: 100 is what a pawn adds to its win/loss logit,
// ln(win / loss) / 2, draws aside. Measured by removing each pawn of 50,000
// positions: 0.60 with 32 pieces on the board, 1.16 with 16, 1.94 with 4.
int to_cp(float q, float d, int pieces) {
    const float win  = std::max((1 + q - d) / 2, 1e-6f), loss = std::max((1 - q - d) / 2, 1e-6f);
    const float pawn = 2.35f * std::exp(-0.0425f * pieces);
    return int(std::lround(50 * std::log(win / loss) / pawn));
}

}  // namespace

struct Engine::Worker {
    explicit Worker(const Eval::NNUE::Network& net) :
        leaf(net) {}
    Position           pos;
    Leaf               leaf;
    std::vector<Move>  applied;  // moves on pos beyond the root
    std::vector<Node*> path;     // root .. leaf of the current playout
    std::vector<Move>  moves;    // the moves along path
    std::thread        thread;
    // What the last comparison of a node's children found. Until the others can have caught up,
    // the same child is best and need not be compared again: the choice is exactly the same.
    struct Choice {
        const Node* node = nullptr;
        u32   visits = 0;                   // of the node, at the comparison
        int   best = 0, end = 0, numEdges = 0;
        float puct = 0, others = 0, most = 0;  // the best score of the other visited children, their largest exploration term
        float visited = 0;                  // the policy mass visited
        u32   kept = 0;                     // times taken again since
    };
    std::vector<Choice> choices = std::vector<Choice>(Choices);
    static constexpr usize Choices = 1024;
    u64                depthSum = 0;  // of this search's playouts, in plies
    int                deepest  = 0;
};

Engine::Engine(int megabytes) {
    select_networks();
    tree.resize(megabytes);
    set_position(StartFEN, {});
}

Engine::~Engine() {
    stop();
    wait();
}

void Engine::set_threads(int n) {
    wait();
    threadCount  = n;
    workersStale = true;
}

void Engine::set_hash(int megabytes) {
    wait();
    tree.resize(megabytes);
    treeFen.clear();
}

bool Engine::load_network(const std::string& directory, const std::string& file) {
    wait();
    network.load(directory, file, evalFile);
    new_game();
    workersStale = true;
    const std::string wanted = file.empty() ? std::string(evalFile.defaultName) : file;
    return evalFile.current && evalFile.current->string() == wanted;
}

// Pin both models through the game, including concurrent selfplay reloads.
void Engine::select_networks() {
    pair             = astra();
    policy           = astra_policy();
    policySharesPair = policy && pair && policy->shares(*pair);
}

void Engine::new_game() {
    wait();
    tree.clear();
    tree.values.clear();
    treeFen.clear();
    select_networks();
    expectedQ[WHITE] = expectedQ[BLACK] = 2;
}

bool Engine::set_position(const std::string& fen, const std::vector<std::string>& moves, bool chess960) {
    wait();
    if (game.set(fen, chess960).has_value())
        return false;
    std::vector<Move> line;
    for (const auto& text : moves)
    {
        const Move m = UCIEngine::to_move(game, text);
        if (m == Move::none())
            return false;
        line.push_back(m);
        game.do_move(m);
    }
    gameFen  = fen;
    gameLine = line;
    return true;
}

void Engine::play(Move m) {
    wait();
    gameLine.push_back(m);
    game.do_move(m);
}

// GUIs that send only a FEN: if the tree holds the game's position, on the
// line from its base to its root or within two plies after the root (our move
// and the reply), rewrites the game as the tree's FEN and moves. Pondering,
// tree reuse and repetition detection then work as with a move list.
void Engine::rebase() {
    // A supplied move list already describes the history. For a bare FEN,
    // key() alone groups multiple clocks and ignores the move number.
    if (treeFen.empty() || !gameLine.empty() || (treeFen == gameFen && treeLine.empty()))
        return;
    auto from = std::make_unique<Position>();
    auto matches = [&] {
        return from->key() == game.key() && from->rule50_count() == game.rule50_count()
            && from->game_ply() == game.game_ply();
    };
    from->set(treeFen, game.is_chess960());
    for (Move m : treeLine)
        from->do_move(m);
    std::vector<Move> path;  // from the base
    for (usize i = treeLine.size();; ++i)
    {
        if (matches())
            break;
        if (i == rootLine.size())
        {
            auto reach = [&](auto& self, int depth) -> bool {
                if (matches())
                    return true;
                if (!depth)
                    return false;
                for (Move m : MoveList<ALL>(*from))
                {
                    from->do_move(m);
                    path.push_back(m);
                    const bool hit = self(self, depth - 1);
                    from->undo_move(m);
                    if (hit)
                        return true;
                    path.pop_back();
                }
                return false;
            };
            if (!reach(reach, 2))
                return;
            break;
        }
        from->do_move(rootLine[i]);
        path.push_back(rootLine[i]);
    }
    game.set(treeFen, game.is_chess960());
    gameFen  = treeFen;
    gameLine = treeLine;
    gameLine.insert(gameLine.end(), path.begin(), path.end());
    for (Move m : gameLine)
        game.do_move(m);
}

// Makes the game's first `plies` moves the tree root. Done at go, not at
// position, so that a ponder search can keep the replies the position
// command already passed. The tree finds any position below its base.
void Engine::move_tree_to(usize plies) {
    const std::vector<Move> target(gameLine.begin(), gameLine.begin() + plies);
    // A previous searchmoves / DTZ filter may have omitted legal edges or
    // produced a proof valid only for the restricted set of moves.
    const bool              held = rootFilter.empty() && treeFen == gameFen && treeLine.size() <= plies
                    && std::equal(treeLine.begin(), treeLine.end(), target.begin())
                    && tree.reroot({target.begin() + treeLine.size(), target.end()});
    rootLine = target;
    if (!held)
    {
        treeFen = gameFen;
        clear_tree();
    }
}

void Engine::noise_priors(float* priors, int count) {
    std::gamma_distribution<float> gamma(rootNoise.alpha, 1);
    float noise[MAX_MOVES], sum = 0;
    for (int i = 0; i < count; ++i)
        sum += noise[i] = gamma(rootNoise.rng);
    for (int i = 0; i < count && sum > 0; ++i)
        priors[i] += rootNoise.share * (noise[i] / sum - priors[i]);
}

// A root kept from the last search has its edges: the visited ones stay a prefix,
// the rest are sorted again by prior. A fresh root gets its noise as it expands.
void Engine::noise_root() {
    Node& root = tree.root();
    if (root.state != EXPANDED)
        return;
    Edge* edges = tree.edges(root);
    float priors[MAX_MOVES];
    int   visited = 0;
    for (int i = 0; i < root.numEdges; ++i)
    {
        priors[i] = edges[i].prior / 65535.0f;
        visited += edges[i].child.load(std::memory_order_relaxed) != 0;
    }
    noise_priors(priors, root.numEdges);
    for (int i = 0; i < root.numEdges; ++i)
        edges[i].prior = u16(std::clamp(std::lround(priors[i] * 65535), 1L, 65535L));
    for (int i = visited + 1; i < root.numEdges; ++i)
        for (int k = i; k > visited && edges[k].prior > edges[k - 1].prior; --k)
            std::swap(edges[k].prior, edges[k - 1].prior), std::swap(edges[k].move, edges[k - 1].move);
}

void Engine::clear_tree() {
    tree.clear();
    treeLine = rootLine;
}

void Engine::go(const Limits& l) {
    wait();
    limits        = l;
    stopRequested = false;
    stopWorkers   = false;
    treeFull      = false;
    ponderHit     = false;
    rebase();
    ponderMove    = l.ponder && !gameLine.empty() ? gameLine.back() : Move::none();
    if (ponderMove)
        game.undo_move(ponderMove);
    move_tree_to(gameLine.size() - bool(ponderMove));
    if (silent)
        run();  // selfplay: its many short searches stay on the caller's thread
    else
        coordinator = std::thread(&Engine::run, this);
}

void Engine::wait() {
    if (coordinator.joinable())
        coordinator.join();
}

void Engine::run() {
    const MoveList<ALL> legal(game);
    if (!legal.size())
    {
        sync_cout << "info depth 0 score " << (game.checkers() ? "mate 0" : "cp 0") << sync_endl;
        while (open_ended() && !stopRequested && !ponderHit)
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        sync_cout << "bestmove (none)" << sync_endl;
        return;
    }

    // Root moves: searchmoves, then Syzygy DTZ ranking keeps only the best-ranked
    // moves. A ponder root is the opponent's turn: it keeps every reply.
    rootFilter.clear();
    tbCardinality = std::min(tbOptions.probeLimit, Tablebases::MaxCardinality);
    for (Move m : limits.ponder ? std::vector<Move>{} : limits.searchmoves)
        if (legal.contains(m))
            rootFilter.push_back(m);
    if (!limits.ponder && tbCardinality >= game.count<ALL_PIECES>() && !game.can_castle(ANY_CASTLING))
    {
        Search::RootMoves rootMoves;
        for (Move m : rootFilter.empty() ? std::vector<Move>(legal.begin(), legal.end()) : rootFilter)
            rootMoves.emplace_back(m);
        const auto config = Tablebases::rank_root_moves(tbOptions, game, rootMoves, true);
        if (config.rootInTB)
        {
            rootFilter.clear();
            for (const auto& rm : rootMoves)
                if (rm.tbRank == rootMoves[0].tbRank)
                    rootFilter.push_back(rm.pv[0]);
            tbCardinality = config.cardinality;
        }
    }
    // An exact tablebase leaf has no edges from which to choose a root move.
    if ((!rootFilter.empty() && tree.root().state == EXPANDED)
        || (tree.root().state != EXPANDED && tree.root().proven != UNPROVEN))
        clear_tree();
    instantMove = legal.size() == 1 ? *legal.begin() : rootFilter.size() == 1 ? rootFilter[0] : Move::none();

    // Time budget.
    const Color us = game.side_to_move();
    optimum = maximum = 0;
    leader            = Move::none();
    if (limits.movetime)
        optimum = maximum = std::max<TimePoint>(1, limits.movetime - param(MoveOverhead));
    else if (limits.time[us])
    {
        const TimePoint t = limits.time[us], inc = limits.inc[us], overhead = param(MoveOverhead);
        const int       mtg = limits.movestogo ? std::min(limits.movestogo, param(TimeMovesToGo))
                                               : param(TimeMovesToGo);
        const TimePoint avail = std::max<TimePoint>(1, t + inc * (mtg - 1) - overhead * (mtg + 1));
        const TimePoint cap   = std::max<TimePoint>(1, limits.movestogo == 1 ? t - overhead : (t - overhead) * 2 / 5);
        optimum = std::min(avail / mtg, cap);
        maximum = std::min(optimum * param(TimeMaxRatio) / 100, cap);
        optimum = std::max<TimePoint>(1, std::min(optimum, maximum));
    }

    if (instantMove && !open_ended() && !silent)
    {
        sync_cout << "bestmove " << UCIEngine::move(instantMove) << sync_endl;
        return;
    }

    if (workersStale || int(workers.size()) != threadCount)
    {
        workers.clear();
        for (int i = 0; i < threadCount; ++i)
            workers.push_back(std::make_unique<Worker>(network));
        workersStale = false;
    }

    tbHits      = 0;
    startVisits = tree.root().n;
    if (rootNoise.share > 0)
        noise_root();
    for (auto& w : workers)
        w->depthSum = w->deepest = w->leaf.valued = 0;
    const bool here    = silent && workers.size() == 1;  // no thread to start, wait for or wake
    bool       running = false;
    auto       start   = [&] {
        if (here)
            return work(*workers[0]);
        for (auto& w : workers)
            w->thread = std::thread(&Engine::work, this, std::ref(*w));
        running = true;
    };
    auto join = [&] {
        for (auto& w : workers)
            w->thread.join();
        running = false;
    };
    start();

    TimePoint lastReport = 0;
    for (;;)
    {
        // Wake every 2 ms, or at the deadline when it is nearer: in time trouble
        // a move has only a few milliseconds.
        if (!here)
        {
            const TimePoint left = maximum && !open_ended() ? maximum - (now() - limits.start) : 2;
            std::this_thread::sleep_for(std::chrono::microseconds(std::clamp<TimePoint>(left * 1000, 50, 2000)));
        }
        if (treeFull && (running || here))
        {
            // An allocation failed and workers left between playouts: prune the
            // coldest subtrees and go on. Nothing is checked per playout for this.
            if (running)
                join();
            const u32 threshold = tree.prune(PruneKeep);
            treeLine            = rootLine;  // pruning makes the root the base
            cuts += threshold > 0;
            if (!silent)
                sync_cout << "info string hash full: dropped subtrees below " << threshold
                          << " visits, " << tree.permille() / 10 << "% in use" << sync_endl;
            treeFull = false;
            if (!tree.full())  // else nothing is left to free: stop as before pruning existed
                stopWorkers = false, start();
        }
        const TimePoint elapsed = now() - limits.start;
        if (should_stop(elapsed))
            break;
        if (!silent && elapsed - lastReport >= 1000)
        {
            report();
            lastReport = elapsed;
        }
    }
    stopWorkers = true;
    if (running)
        join();
    treeFull = false;
    if (const TimePoint spent = now() - limits.start; spent >= 100)
        playoutRate = double(playouts()) / spent;

    if (limits.ponder)
    {
        if (!silent)
            report();
        if (ponderMove)
            game.do_move(ponderMove);  // back to the position the GUI gave
        if (ponderHit && !stopRequested)
        {
            // Continue as a normal search of that position, timed from the hit.
            if (ponderMove)
                move_tree_to(gameLine.size());
            limits.ponder = false;
            limits.start  = ponderHitAt;
            ponderHit     = false;
            ponderMove    = Move::none();
            return run();
        }
    }
    if (silent)
        return;
    if (!limits.ponder)
    {
        if (const u32 best = best_child(tree.root()))
            expectedQ[game.side_to_move()] = tree.node(best).q();
        report();
    }

    // The answer is for the GUI's position: under the predicted reply if pondering.
    Node* top = &tree.root();
    if (ponderMove)
    {
        const u32 c = child_of(tree.root(), ponderMove);
        top         = c && tree.node(c).state == EXPANDED ? &tree.node(c) : nullptr;
    }
    const Move    move  = top ? best_move(*top) : Move::none();
    const u32     next  = move ? child_of(*top, move) : 0;
    const Move    reply = next && tree.node(next).state == EXPANDED ? best_move(tree.node(next)) : Move::none();
    std::ostringstream out;
    out << "bestmove " << UCIEngine::move(move ? move : *MoveList<ALL>(game).begin());
    if (reply)
        out << " ponder " << UCIEngine::move(reply);
    sync_cout << out.str() << sync_endl;
}

u32 Engine::child_of(Node& node, Move m) {
    Edge* edges = tree.edges(node);
    for (int i = 0; node.state == EXPANDED && i < node.numEdges; ++i)
        if (edges[i].move == m)
            return edges[i].child;
    return 0;
}

Move Engine::best_move(Node& node) {
    const u32 best  = best_child(node);
    Edge*     edges = tree.edges(node);
    for (int i = 0; best && i < node.numEdges; ++i)
        if (edges[i].child == best)
            return edges[i].move;
    return Move::none();
}

bool Engine::should_stop(TimePoint elapsed) {
    if (stopRequested || (limits.ponder && ponderHit))
        return true;
    if (open_ended())
        return false;
    Node& root = tree.root();
    if (stopWorkers || settled())
        return true;
    if (nodes_done())
        return true;
    if (!optimum)
        return false;
    if (elapsed >= maximum)
        return true;
    if (limits.movetime)  // no clock to save time for: use all of it
        return false;

    // The two most visited root moves, and the best valued one.
    u32   bestN = 0, secondN = 0, mostVisited = 0, bestValued = 0;
    float bestQ = -2;
    Move  first = Move::none();
    Edge* edges = tree.edges(root);
    for (int i = 0; root.state == EXPANDED && i < root.numEdges; ++i)
        if (const u32 c = edges[i].child)
        {
            const u32 n = tree.node(c).n;
            if (n > bestN)
                secondN = bestN, bestN = n, mostVisited = c, first = edges[i].move;
            else if (n > secondN)
                secondN = n;
        }
    for (int i = 0; root.state == EXPANDED && i < root.numEdges; ++i)
        if (const u32 c = edges[i].child; c && tree.node(c).n * 10 > bestN)
            if (tree.node(c).q() > bestQ)
                bestQ = tree.node(c).q(), bestValued = c;

    if (first != leader)
        leader = first, leaderSince = elapsed;

    // Satisficing: past SatisficePct of the optimum, play a move that is both the
    // most visited and the best valued, has led for the latter half of the
    // search, and keeps the value our last move expected (a reply we foresaw,
    // or a gift). Surprises show as a new leader or a lower value, and get the
    // full budget. The time saved stays on the clock for the moves that need it.
    if (elapsed * 100 >= optimum * param(SatisficePct) && mostVisited == bestValued
        && leaderSince * 2 <= elapsed
        && tree.node(mostVisited).q() >= expectedQ[game.side_to_move()] - paramf(SatisficeMargin, 1000))
        return true;

    // Past the optimum, keep going only while the most visited move is not the best valued.
    if (elapsed >= optimum)
        return mostVisited == bestValued;

    // Lc0 smart pruning: stop once no other move can catch up in the remaining time.
    if (param(SmartPruning) && elapsed > 0)
    {
        // The first milliseconds understate the rate (threads and caches warm
        // up): a reused tree's lead would stop the search before it started.
        const double rate      = std::max(double(playouts()) / elapsed, playoutRate);
        const double remaining = rate * (optimum - elapsed) * 100 / param(SmartPruning);
        if (bestN - secondN > remaining)
            return true;
    }
    return false;
}

void Engine::work(Worker& w) {
    w.pos.set(game.fen(), game.is_chess960());
    w.pos.copy_state_infos(game);
    w.leaf.tbCardinality = tbCardinality, w.leaf.rule50 = tbOptions.rule50;
    w.leaf.reset(w.pos, pair.get());
    w.applied.clear();
    std::fill(w.choices.begin(), w.choices.end(), Worker::Choice{});

    while (!stopWorkers)
    {
        if (!select(w))
        {
            std::this_thread::yield();
            continue;
        }

        // Bring the board to the leaf, reusing the common prefix with the last playout.
        usize common = 0;
        while (common < w.applied.size() && common < w.moves.size() && w.applied[common] == w.moves[common])
            ++common;
        while (w.applied.size() > common)
        {
            w.leaf.undo_move(w.pos, w.applied.back());
            w.applied.pop_back();
        }
        while (w.applied.size() < w.moves.size())
        {
            w.leaf.do_move(w.pos, w.moves[w.applied.size()]);
            w.applied.push_back(w.moves[w.applied.size()]);
        }

        float x, d;
        evaluate_leaf(w, x, d);
        if (w.path.back()->proven != UNPROVEN)
            prove_path(w);
        backup(w, x, d);
        w.depthSum += w.moves.size(), w.deepest = std::max(w.deepest, int(w.moves.size()));

        if (nodes_done() || (!open_ended() && settled()))
            stopWorkers = true;
    }
}

// Walks from the root to a leaf, marking the path in flight. Returns false on
// a collision with another thread's unfinished expansion.
bool Engine::select(Worker& w) {
    w.path.clear();
    w.moves.clear();
    Node* node = &tree.root();
    node->inFlight.fetch_add(1, std::memory_order_relaxed);
    w.path.push_back(node);

    for (;;)
    {
        // A root with a mate goes on over all its moves, for a shorter one.
        const bool atRoot = w.path.size() == 1;
        if (node->proven != UNPROVEN && !(atRoot && node->state == EXPANDED && !settled()))
            return true;
        u8 state = node->state.load(std::memory_order_acquire);
        if ((state == FRESH || state == EVALUATED) && node->state.compare_exchange_strong(state, EXPANDING))
            return true;
        if (state != EXPANDED)
            break;
        if (w.moves.size() >= MaxTreeDepth)
            return true;

        // PUCT with first-play urgency reduced by the policy mass already visited.
        Edge*       edges   = tree.edges(*node);
        const u32   n       = node->n.load(std::memory_order_relaxed);
        const u32   visits  = std::max<u32>(1, n + node->inFlight.load(std::memory_order_relaxed) - 1);
        const float base    = float(param(CPuctBase));
        const float cpuct   = paramf(CPuct, 1000) + paramf(CPuctFactor, 1000) * std::log((n + base) / base);
        const float puct    = cpuct * std::sqrt(float(visits));
        Worker::Choice& choice = w.choices[(reinterpret_cast<std::uintptr_t>(node) >> 5) & (Worker::Choices - 1)];
        int best = -1;
        if (choice.node == node && visits == choice.visits + choice.kept + 1 && choice.numEdges == node->numEdges)
        {
            const Edge&  e     = edges[choice.best];
            const Node&  child = tree.node(e.child.load(std::memory_order_acquire));
            const u32    cn    = child.n.load(std::memory_order_relaxed), cf = child.inFlight.load(std::memory_order_relaxed);
            const float  mine  = child.q() + puct * (e.prior / 65535.0f) / (1 + cn + cf);
            float        rival = choice.others + choice.most * std::max(0.f, puct / choice.puct - 1);
            if (choice.end < node->numEdges)
                rival = std::max(rival, -node->q() - paramf(FpuReduction, 1000) * std::sqrt(choice.visited) + puct * (edges[choice.end].prior / 65535.0f));
            if (mine > rival + 1e-5f)
                best = choice.best, ++choice.kept;
        }
        if (best < 0)
        {
        // One pass over the children, each read once. A child without visits
        // is valued at the first-play urgency, which needs the policy mass
        // visited: its score is finished after the pass, with the same
        // arithmetic, so the choice is the same as scoring in a second pass.
        float visited = 0, score[MAX_MOVES], explore[MAX_MOVES];
        int   pending[MAX_MOVES], np = 0, end = 0, win = -1;
        bool  unvisited = false;
        for (; end < node->numEdges; ++end)
        {
            const float prior = edges[end].prior / 65535.0f;
            const u32   c     = edges[end].child.load(std::memory_order_acquire);
            if (!c)
            {
                unvisited = true;  // unvisited edges are sorted by prior: only the first can win
                break;
            }
            const Node& child  = tree.node(c);
            const u8    proven = child.proven.load(std::memory_order_relaxed);
            if (proven == PROVEN_WIN && !atRoot)
            {
                win = end;
                break;
            }
            const u32 cn = child.n.load(std::memory_order_relaxed);
            const u32 cf = child.inFlight.load(std::memory_order_relaxed);
            if (cn)
                visited += prior;
            const float u = explore[end] = puct * prior / (1 + cn + cf);
            if (cn || proven)
                score[end] = child.q() + u;
            else
                score[end] = u, pending[np++] = end;
        }
        const float fpu = -node->q() - paramf(FpuReduction, 1000) * std::sqrt(visited);
        for (int k = 0; k < np; ++k)
            score[pending[k]] = fpu + score[pending[k]];

        best = 0;
        if (win >= 0)
            best = win;
        else
        {
            float bestScore = -1e9f;
            for (int i = 0; i < end; ++i)
                if (score[i] > bestScore)
                    bestScore = score[i], best = i;
            if (unvisited && fpu + puct * (edges[end].prior / 65535.0f) > bestScore)
                best = end;
        }
        choice.node = nullptr;
        if (win < 0 && !np && best < end)  // a visited child, and nobody else's visits unfinished
        {
            choice = {node, visits, best, end, int(node->numEdges), puct, -1e9f, 0, visited, 0};
            for (int i = 0; i < end; ++i)
                if (i != best)
                    choice.others = std::max(choice.others, score[i]), choice.most = std::max(choice.most, explore[i]);
        }
        }

        Edge& edge  = edges[best];
        u32   child = edge.child.load(std::memory_order_acquire);
        if (!child)
        {
            const u32 fresh = tree.new_node();
            if (!fresh)
            {
                treeFull = stopWorkers = true;
                break;
            }
            child = edge.child.compare_exchange_strong(child, fresh) ? fresh : child;
        }
        node = &tree.node(child);
        node->inFlight.fetch_add(1, std::memory_order_relaxed);
        w.path.push_back(node);
        w.moves.push_back(edge.move);
    }

    for (Node* p : w.path)
        p->inFlight.fetch_sub(1, std::memory_order_relaxed);
    return false;
}

// Values the leaf for the side that moved into it (x = win - loss, d = draw).
// A first visit only values the node. A second visit expands it and continues
// into its highest-prior child, the move PUCT picks when no child is visited,
// so the prior is computed only for nodes the search returns to.
void Engine::evaluate_leaf(Worker& w, float& x, float& d) {
    Node&     leaf = *w.path.back();
    Position& pos  = w.pos;
    const int ply  = int(w.moves.size());

    auto prove = [&](Proven result, bool pathDependent, u8 mate = 0) {
        leaf.mate          = mate;
        leaf.pathDependent = pathDependent;
        leaf.proven        = result;
        leaf.state         = FRESH;  // re-expandable if tree reuse drops the proof
        x                  = float(int(result) - 2);
        d                  = result == PROVEN_DRAW;
    };

    if (const u8 p = leaf.proven)
    {
        x = float(int(p) - 2);
        d = p == PROVEN_DRAW;
        return;
    }
    if (leaf.state == EXPANDED)  // at the depth cap
    {
        const WDL v = w.leaf.evaluate(pos, ply);
        x = -v.q(), d = v.d;
        return;
    }

    if (ply > 0 && pos.is_draw(ply))
        return prove(PROVEN_DRAW, true);
    if (ply > 0 && insufficient_material(pos))
        return prove(PROVEN_DRAW, false);

    Move  list[MAX_MOVES];
    int   count = int(generate<ALL>(pos, list) - list);
    if (!count)
        return prove(pos.checkers() ? PROVEN_WIN : PROVEN_DRAW, false);

    if (ply > 0 && tbCardinality >= popcount(pos.pieces()) && !pos.rule50_count()
        && !pos.can_castle(ANY_CASTLING))
    {
        Tablebases::ProbeState state;
        const int wdl = Tablebases::probe_wdl(pos, &state);
        if (state != Tablebases::FAIL)
        {
            ++tbHits;
            // Cursed wins and blessed losses are draws under the 50-move rule.
            const int v = tbOptions.rule50 ? (wdl > 1) - (wdl < -1) : (wdl > 0) - (wdl < 0);
            return prove(v > 0 ? PROVEN_LOSS : v < 0 ? PROVEN_WIN : PROVEN_DRAW, false, 255);
        }
    }

    if (ply == 0 && !rootFilter.empty())
        count = int(std::remove_if(list, list + count,
                                   [&](Move m) {
                                       return std::find(rootFilter.begin(), rootFilter.end(), m)
                                           == rootFilter.end();
                                   })
                    - list);

    if (!leaf.n.load(std::memory_order_relaxed) || ply >= MaxTreeDepth)
    {
        if (!tree.values.probe(value_key(pos), x, d))
        {
            const WDL v = w.leaf.evaluate(pos, ply);
            x = -v.q(), d = v.d;
            tree.values.store(value_key(pos), x, d);

            // Always retain the move for ordering. Only seed the child's
            // full-depth cache entry when no line hit the shorter horizon.
            leaf.qsearchBest = w.leaf.best;
            if (leaf.qsearchBest && w.leaf.childReusable)
            {
                const WDL c = w.leaf.bestChild;
                w.leaf.do_move(pos, w.leaf.best);
                tree.values.store(value_key(pos), -c.q(), c.d);
                w.leaf.undo_move(pos, leaf.qsearchBest);
            }
        }
        leaf.state.store(EVALUATED, std::memory_order_release);
        return;
    }

    float priors[MAX_MOVES];
    policy_priors(pos, list, count, priors, policy.get(), policySharesPair ? &w.leaf : nullptr);
    if (!ply && rootNoise.share > 0)
        noise_priors(priors, count);
    // Edges by prior, after the first visit's best capture: its value is known,
    // so this playout visits it first (children always fill a prefix of the edges).
    // A stable insertion sort: few moves, and no buffer to allocate as std::stable_sort's.
    int  order[MAX_MOVES];
    auto before = [&](int a, int b) {
        const bool qa = list[a] == leaf.qsearchBest, qb = list[b] == leaf.qsearchBest;
        return qa != qb ? qa : priors[a] > priors[b];
    };
    for (int i = 0; i < count; ++i)
    {
        int k = i;
        for (; k > 0 && before(i, order[k - 1]); --k)
            order[k] = order[k - 1];
        order[k] = i;
    }

    const u32 offset = tree.new_edges(count);
    const u32 child  = offset ? tree.new_node() : 0;
    if (!child)
    {
        treeFull = stopWorkers = true;
        x = float(leaf.wl.load()), d = leaf.d.load();
        leaf.state.store(EVALUATED, std::memory_order_release);
        return;
    }
    leaf.edges  = offset;
    Edge* edges = tree.edges(leaf);
    for (int i = 0; i < count; ++i)
    {
        edges[i].move  = list[order[i]];
        edges[i].prior = u16(std::clamp(std::lround(priors[order[i]] * 65535), 1L, 65535L));
        edges[i].child.store(0, std::memory_order_relaxed);
    }
    Node& next = tree.node(child);
    next.state.store(EXPANDING, std::memory_order_relaxed);
    next.inFlight.store(1, std::memory_order_relaxed);
    edges[0].child.store(child, std::memory_order_relaxed);
    leaf.numEdges = u8(count);
    leaf.state.store(EXPANDED, std::memory_order_release);

    w.path.push_back(&next);
    w.moves.push_back(edges[0].move);
    w.leaf.do_move(pos, edges[0].move);
    w.applied.push_back(edges[0].move);
    evaluate_leaf(w, x, d);
}

// After the leaf is proven, proves its ancestors where the children allow:
// one winning reply proves a loss for the mover, all children proven gives the best.
// The mate is the shortest winning reply's, or the longest defence's.
void Engine::prove_path(Worker& w) {
    for (int i = int(w.path.size()) - 2; i >= 0; --i)
    {
        Node& p = *w.path[i];
        if (p.proven != UNPROVEN && i)  // the root may still find a shorter mate
            continue;
        if (p.state != EXPANDED)
            return;
        Edge* edges = tree.edges(p);
        int   best  = -2, mate = 0;
        bool  all = true, pathDependent = false, won = false;
        for (int k = 0; k < p.numEdges; ++k)
        {
            const u32 c = edges[k].child;
            const u8  r = c ? tree.node(c).proven.load() : u8(UNPROVEN);
            if (r == UNPROVEN)
            {
                all = false;
                continue;
            }
            const int v = int(r) - 2, m = tree.node(c).mate;  // for the side to move at p
            if (v == 1)
            {
                if (!won || m < mate)
                    mate = m, pathDependent = tree.node(c).pathDependent;
                won = true;
            }
            else if (!won)
            {
                if (v == -1)
                    mate = std::max(mate, m);
                best = std::max(best, v), pathDependent |= tree.node(c).pathDependent;
            }
        }
        if (!won && !all)
            return;
        p.pathDependent = pathDependent;
        p.mate          = u8(std::min(mate + 1, 255));
        p.proven        = won ? PROVEN_LOSS : Proven(2 - best);
    }
}

void Engine::backup(Worker& w, float x, float d) {
    for (int i = int(w.path.size()) - 1; i >= 0; --i, x = -x)
    {
        Node& n = *w.path[i];
        lock(n);
        // The last child needed to prove a draw may itself be a losing move.
        // Above a solved node back up the proof, as the selfplay worker does.
        if (const u8 p = n.proven.load(std::memory_order_relaxed))
            x = float(int(p) - 2), d = p == PROVEN_DRAW;
        const u32    visits = n.n.load(std::memory_order_relaxed) + 1;
        const double wl     = n.wl.load(std::memory_order_relaxed);
        const float  dr     = n.d.load(std::memory_order_relaxed);
        n.wl.store(wl + (x - wl) / visits, std::memory_order_relaxed);
        n.d.store(dr + (d - dr) / visits, std::memory_order_relaxed);
        n.n.store(visits, std::memory_order_release);
        n.inFlight.fetch_sub(1, std::memory_order_relaxed);
        unlock(n);
    }
}

// Proven wins first, the shortest mate before others; proven losses last, the
// longest mate before others; otherwise most visits, then value.
u32 Engine::best_child(Node& node) {
    u32   best = 0;
    auto  rank = [&](u32 c) {
        const Node& n = tree.node(c);
        const int   p = n.proven == PROVEN_WIN ? 2 : n.proven == PROVEN_LOSS ? 0 : 1;
        return std::make_tuple(p, p == 2 ? 255 - n.mate : p == 0 ? int(n.mate) : 0, n.n.load(), n.q());
    };
    Edge* edges = tree.edges(node);
    for (int i = 0; node.state == EXPANDED && i < node.numEdges; ++i)
        if (const u32 c = edges[i].child; c && (tree.node(c).n || tree.node(c).proven))
            if (!best || rank(c) > rank(best))
                best = c;
    return best;
}

// While pondering, reports the line after the predicted reply, as the GUI expects.
void Engine::report() {
    const u32 top = ponderMove ? child_of(tree.root(), ponderMove) : 0;
    if (ponderMove && (!top || tree.node(top).state != EXPANDED))
        return;
    Node&     root = top ? tree.node(top) : tree.root();
    const u32 best = best_child(root);
    if (!best)
        return;

    std::string       pv;
    std::vector<Move> line;
    for (Node* n = &root; n->state == EXPANDED;)
    {
        const u32 c = best_child(*n);
        if (!c)
            break;
        Edge* edges = tree.edges(*n);
        for (int i = 0; i < n->numEdges; ++i)
            if (edges[i].child == c)
            {
                pv += " " + UCIEngine::move(edges[i].move);
                line.push_back(edges[i].move);
            }
        n = &tree.node(c);
    }

    const Node&     b       = tree.node(best);
    const float     q       = b.q();
    const float     dr      = b.proven ? float(b.proven == PROVEN_DRAW) : b.d.load();
    const int       w       = std::clamp(int(std::lround(500 * (1 + q - dr))), 0, 1000);
    const int       l       = std::clamp(int(std::lround(500 * (1 - q - dr))), 0, 1000 - w);
    const TimePoint elapsed = std::max<TimePoint>(1, now() - limits.start);

    // A proven line is a mate only if it ends in checkmate; otherwise a tablebase result.
    std::ostringstream score;
    if (b.proven == PROVEN_WIN || b.proven == PROVEN_LOSS)
    {
        auto end = std::make_unique<Position>();
        end->set(game.fen(), game.is_chess960());
        end->copy_state_infos(game);
        if (ponderMove)
            end->do_move(ponderMove);
        for (Move m : line)
            end->do_move(m);
        const int  plies = int(line.size());
        const bool mate  = end->checkers() && !MoveList<ALL>(*end).size();
        if (mate)
            score << "mate " << (b.proven == PROVEN_WIN ? (plies + 1) / 2 : -(plies / 2));
        else
            score << "cp " << (b.proven == PROVEN_WIN ? 20000 - plies : plies - 20000);
    }
    else
        score << "cp " << to_cp(q, dr, game.count<ALL_PIECES>());

    // Depth is the principal variation's length: nothing is counted per playout.
    sync_cout << "info depth " << line.size() << " time " << elapsed << " nodes " << root.n
              << " nps " << playouts() * 1000 / elapsed
              << " tbhits " << tbHits << " score " << score.str() << " wdl " << w << " "
              << 1000 - w - l << " " << l << " pv" << pv << sync_endl;
}

Move Engine::search(u64 visits, Report& report) {
    wait();
    Limits l;
    l.nodes = visits, l.total = true, l.start = now();
    silent = true, cuts = 0;
    go(l);
    wait();
    silent = false;

    report = {};
    report.playouts = playouts(), report.cuts = cuts;
    for (auto& w : workers)
        report.depthSum += w->depthSum, report.valued += w->leaf.valued, report.deepest = std::max(report.deepest, w->deepest);
    Node& root  = tree.root();
    Edge* edges = tree.edges(root);
    for (int i = 0; root.state == EXPANDED && i < root.numEdges; ++i)
        report.moves.push_back({edges[i].move, edges[i].child ? tree.node(edges[i].child).n.load() : 0});
    return best_move(root);
}

void Engine::bench(int nodes) {
    static const char* fens[] = {
      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 10",
      "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 11",
      "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
      "rq3rk1/ppp2ppp/1bnpb3/3N2B1/3NP3/7P/PPPQ1PP1/2KR3R w - - 7 14",
      "r1bq1r1k/1pp1n1pp/1p1p4/4p2Q/4Pp2/1BNP4/PPP2PPP/3R1RK1 w - - 2 14",
      "r3r1k1/2p2ppp/p1p1bn2/8/1q2P3/2NPQN2/PPP3PP/R4RK1 b - - 2 15",
      "6k1/6p1/6Pp/ppp5/3pn2P/1P3K2/1PP2P2/3N4 b - - 0 1",
      "3b4/5kp1/1p1p1p1p/pP1PpP1P/P1P1P3/3KN3/8/8 w - - 0 1",
      "2K5/p7/7P/5pR1/8/5k2/r7/8 w - - 0 1",
      "8/6pk/1p6/8/PP3p1p/5P2/4KP1q/3Q4 w - - 0 1",
      "7k/3p2pp/4q3/8/4Q3/5Kp1/P6b/8 w - - 0 1",
    };
    silent              = true;
    u64       total     = 0, signature = 0, qnodes = 0;
    TimePoint elapsed   = 0;
    for (const char* fen : fens)
    {
        set_position(fen, {});
        new_game();
        Limits l;
        l.nodes = u64(nodes);
        l.start = now();
        go(l);
        wait();
        elapsed += now() - l.start;
        total += playouts();
        const u32 best = best_child(tree.root());
        for (int i = 0; best && i < tree.root().numEdges; ++i)
            if (tree.edges(tree.root())[i].child == best)
                signature = signature * 31 + tree.edges(tree.root())[i].move.raw();
        signature = signature * 31 + tree.root().n;
    }
    for (auto& w : workers)
        qnodes += w->leaf.qnodes;
    silent = false;
    set_position(StartFEN, {});
    new_game();
    std::cerr << "\n==========================="
              << "\nTotal time (ms) : " << elapsed << "\nPlayouts searched  : " << total
              << "\nNodes searched  : " << qnodes << "\nPlayouts/second    : "
              << total * 1000 / std::max<TimePoint>(1, elapsed) << "\nSignature       : " << signature
              << std::endl;
}

}  // namespace Stockfish
