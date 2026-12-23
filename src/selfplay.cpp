// SPDX-License-Identifier: GPL-3.0-or-later
// Training mode (built with -DCHESSIL_SELFPLAY only): selfplay games for the
// value network and the policy table, as AlphaZero: a tree search per move
// with the table's priors and the value network at the leaves (mates, draws
// and Syzygy positions in the tree are exact; set SyzygyPath first: games end
// on reaching the tables, with their result; tb_playout plays them out), the
// game's result the value target for every
// position of the game, and the search's improved policy the policy target.
//
// The search is AlphaZero's selfplay (Silver et al., Science 2018) with the
// chessil engine's selection (PUCT, first-play urgency, proofs: select());
// Dirichlet(0.3) noise on the root's priors, weight 0.25; the kept subtree of
// the move played is reused, its visits counting toward `sims`. The move played:
// the most visited (no sampled opening moves: their decisive games taught the
// value net draws as losses; opening variety comes from Chess960 starts). The
// policy target: the root's visit counts.
#ifdef CHESSIL_SELFPLAY

    #include "selfplay.h"

    #include <algorithm>
    #include <array>
    #include <atomic>
    #include <cmath>
    #include <cstdio>
    #include <functional>
    #include <iostream>
    #include <memory>
    #include <mutex>
    #include <random>
    #include <string>
    #include <sys/stat.h>
    #include <thread>
    #include <vector>
    #include <immintrin.h>

    #include "movegen.h"
    #include "params.h"
    #include "policy.h"
    #include "position.h"
    #include "syzygy/tbprobe.h"
    #include "tree.h"
    #include "../tools/net_model.h"
    #include "../tools/train_stream.h"

namespace Stockfish {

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

namespace {

bool bare_kings_or_one_minor(const Position& pos) {
    return !pos.pieces(PAWN, ROOK, QUEEN) && popcount(pos.pieces(KNIGHT, BISHOP)) <= 1;
}

// The game's result for the side to move if it is decided (-1 lost, 0 drawn,
// 1 won), else 2: by the rules, or exactly by Syzygy (WDL, and DTZ for the
// 50-move rule: a won position converts only if |dtz| + rule50 <= 100).
int terminal(Position& p, int legal) {
    if (!legal)
        return p.checkers() ? -1 : 0;
    if (p.is_draw(0) || bare_kings_or_one_minor(p))
        return 0;
    if (popcount(p.pieces()) > Tablebases::MaxCardinality || p.can_castle(ANY_CASTLING))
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

using Params = std::shared_ptr<const std::vector<float>>;
Params CurrentNet;  // read and replaced with std::atomic_load / atomic_store
std::atomic<u64> NetNumber{0};  // loads so far: the network's part of value keys
std::mutex       NetMutex;      // CurrentNet and NetNumber change together

// net_train's net.bin: u64 count, i64 step, the parameters.
Params load_net(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f)
        return nullptr;
    uint64_t n = 0;
    int64_t  step;
    auto     p  = std::make_shared<std::vector<float>>(NetModel::NParams);
    const bool ok = fread(&n, 8, 1, f) == 1 && n == NetModel::NParams && fread(&step, 8, 1, f) == 1
                 && fread(p->data(), 4, n, f) == n;
    fclose(f);
    return ok ? p : nullptr;
}

struct Node {
    int   edge0 = 0, edges = 0;
    int   visits = 0;
    float sum    = 0;  // of values for the side that moved into the node
    float v      = 0;  // the network's value for the side to move, or the exact one
    bool  exact  = false;  // by the rules or Syzygy, or proven from the children
    short plies  = 0;      // when exact: to the end of the game, by the proof
};

// Network values by position, shared by all games and threads (the engine's
// ValueCache). The key covers everything the value depends on: the pieces and
// the side to move (Position::key), the 50-move count and the network, by its
// load number.
ValueCache Values;
u64 value_key(const Position& p, u64 netNumber) {
    return p.key() ^ (u64(std::min(p.rule50_count(), 127)) * 0x9E3779B97F4A7C15ull)
         ^ (netNumber * 0xD6E8FEB86659FD93ull);
}

struct Edge {
    Move  move;
    float prior;
    int   child = -1;
};

// A node's network inputs from each colour's point of view: one bitboard per
// piece kind (ours first, pawn..king), in that colour's oriented squares
// (P_hm: flipped for black, mirrored when its king is on files a-d), so a
// feature is kind * 64 + square, as in NetModel::make_sample.
struct Features {
    Bitboard bb[COLOR_NB][12];
    bool     mirrored[COLOR_NB];
};

Bitboard mirror_files(Bitboard b) {
    b = ((b >> 1) & 0x5555555555555555ULL) | ((b & 0x5555555555555555ULL) << 1);
    b = ((b >> 2) & 0x3333333333333333ULL) | ((b & 0x3333333333333333ULL) << 2);
    return ((b >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((b & 0x0F0F0F0F0F0F0F0FULL) << 4);
}

void features(const Position& p, Features& f) {
    for (Color c : {WHITE, BLACK})
    {
        f.mirrored[c] = file_of(p.square<KING>(c)) < FILE_E;
        for (Color col : {WHITE, BLACK})
            for (PieceType t = PAWN; t <= KING; ++t)
            {
                Bitboard b = p.pieces(col, t);
                if (c == BLACK)
                    b = __builtin_bswap64(b);
                if (f.mirrored[c])
                    b = mirror_files(b);
                f.bb[c][(col != c) * 6 + t - 1] = b;
            }
    }
}

struct Player {
    const SelfPlayConfig&     config;
    std::mt19937_64           rng;
    std::unique_ptr<Position> game = std::make_unique<Position>();
    // The tree's nodes: this game's share of Hash, about 8 KB a node with its edges and inputs.
    int treeNodes = int(std::max<size_t>(2, (size_t(config.hashMB) << 20) / 8192 / size_t(std::max(1, config.threads))));
    u64 depthSum = 0, simCount = 0;  // simulations' depths, reported after each game
    int depthMax = 0;
    std::vector<u16>          out;
    std::vector<Node>         nodes;
    std::vector<Edge>         edges;
    std::vector<Features>     feats;  // per node, for its children's first layers
    std::vector<float>        accs;   // per node: the first layer of white, then black
    std::vector<Node>         n2;     // the kept subtree, while advance() copies it
    std::vector<Edge>         e2;
    std::vector<Features>     f2;
    std::vector<float>        a2;
    Params                    net;
    NetModel::Work            work;
    double                    checkMax = 0;  // check mode: largest difference to the reference
    u64                       checked  = 0;
    u64                       netNumber = 0;  // net's, for value keys
    u64                       hits = 0, evals = 0, proofs = 0, proofsChecked = 0;
    double                    hitMax = 0;    // check mode: largest difference of a cached value

    static constexpr int L1 = NetModel::L1;
    float* acc(int i, Color c) { return accs.data() + (size_t(i) * 2 + c) * L1; }

    // Node i's first layers (and features): from its parent's when the parent
    // has them, otherwise in full. Only the changed piece rows are applied.
    void first_layers(int i, const Position& p, int parent) {
        if (feats.size() < nodes.size())
            feats.resize(nodes.size()), accs.resize(nodes.size() * 2 * L1);
        const float* P = net->data();
        Features&    f = feats[i];
        features(p, f);
        for (Color c : {WHITE, BLACK})
        {
            float* __restrict a = acc(i, c);
            const bool incremental = parent >= 0 && feats[parent].mirrored[c] == f.mirrored[c];
            if (incremental)
                std::copy(acc(parent, c), acc(parent, c) + L1, a);
            else
                std::copy(P + NetModel::oFB, P + NetModel::oFB + L1, a);
            for (int k = 0; k < 12; ++k)
            {
                const Bitboard old = incremental ? feats[parent].bb[c][k] : 0;
                for (Bitboard b = old & ~f.bb[c][k]; b;)
                {
                    const float* __restrict row = P + NetModel::oFT + size_t(k * 64 + pop_lsb(b)) * L1;
                    for (int j = 0; j < L1; ++j) a[j] -= row[j];
                }
                for (Bitboard b = f.bb[c][k] & ~old; b;)
                {
                    const float* __restrict row = P + NetModel::oFT + size_t(k * 64 + pop_lsb(b)) * L1;
                    for (int j = 0; j < L1; ++j) a[j] += row[j];
                }
            }
        }
    }

    alignas(32) float x[L1];  // the first layers' clipped pairwise products, side to move first
    int               nz[L1 + 8];

    // The network's W - L for node i's side to move, from its first layers:
    // NetModel::run's forward pass (check mode compares the two), with AVX2
    // and without branches, as the first layers' signs are unpredictable.
    float evaluate(int i, const Position& p) {
        const float* P   = net->data();
        const Color  stm = p.side_to_move();
        Net::Board   b;
        for (Color col : {WHITE, BLACK})
            for (PieceType t = PAWN; t <= KING; ++t)
                b.by[col][t] = p.pieces(col, t);
        b.occ = p.pieces(), b.stm = stm, b.rule50 = std::min(p.rule50_count(), 127);
        NetModel::Sample s{};
        NetModel::set_facts(b, s);
        using namespace NetModel;
        const int    st  = s.stack;
        float        psq[2];
        const __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1);
        auto clip = [&](__m256 v) { return _mm256_min_ps(_mm256_max_ps(v, zero), one); };
        for (int q = 0; q < 2; ++q)
        {
            const Color  c = q == 0 ? stm : ~stm;
            const float* a = acc(i, c);
            psq[q]         = 0;
            for (int k = 0; k < 12; ++k)
                for (Bitboard bb = feats[i].bb[c][k]; bb;)
                    psq[q] += P[oPQ + (k * 64 + pop_lsb(bb)) * Stacks + st];
            for (int j = 0; j < Half; j += 8)
                _mm256_store_ps(x + q * Half + j,
                                _mm256_mul_ps(clip(_mm256_loadu_ps(a + j)), clip(_mm256_loadu_ps(a + j + Half))));
        }
        // fc0 over the nonzero products, listed without branches.
        static const auto Index = [] {
            std::array<std::array<int8_t, 8>, 256> t{};
            for (int m = 0; m < 256; ++m)
                for (int b = 0, k = 0; b < 8; ++b)
                    if (m >> b & 1) t[m][k++] = int8_t(b);
            return t;
        }();
        int nn = 0;
        for (int i0 = 0; i0 < L1; i0 += 8)
        {
            const unsigned m = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(x + i0), zero, _CMP_NEQ_OQ));
            for (int b = 0; b < 8; ++b) nz[nn + b] = i0 + Index[m][b];
            nn += popcount(m);
        }
        const float* B1 = P + oB1 + st * L2;
        __m256 z[4] = {_mm256_loadu_ps(B1), _mm256_loadu_ps(B1 + 8), _mm256_loadu_ps(B1 + 16), _mm256_loadu_ps(B1 + 24)};
        const float* W1 = P + oW1 + size_t(st) * L1 * L2;
        for (int q = 0; q < nn; ++q)
        {
            const __m256 xi  = _mm256_set1_ps(x[nz[q]]);
            const float* row = W1 + size_t(nz[q]) * L2;
            for (int r = 0; r < 4; ++r) z[r] = _mm256_add_ps(z[r], _mm256_mul_ps(xi, _mm256_loadu_ps(row + 8 * r)));
        }
        for (int f = 0; f < Facts; ++f)
            for (int r = 0; r < 4; ++r)
                z[r] = _mm256_add_ps(z[r], _mm256_loadu_ps(P + oE + size_t(s.fact[f]) * L2 + 8 * r));
        alignas(32) float z0[L2], a[AAll];
        for (int r = 0; r < 4; ++r)
        {
            _mm256_store_ps(z0 + 8 * r, z[r]);
            const __m256 c = clip(z[r]);
            _mm256_store_ps(a + 8 * r, _mm256_mul_ps(c, c)), _mm256_store_ps(a + L2 + 8 * r, c);
        }
        auto dot = [](const float* w, const float* v, int n) {
            __m256 s0 = _mm256_setzero_ps(), s1 = s0;
            for (int k = 0; k < n; k += 16)
                s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(w + k), _mm256_load_ps(v + k))),
                s1 = _mm256_add_ps(s1, _mm256_mul_ps(_mm256_loadu_ps(w + k + 8), _mm256_load_ps(v + k + 8)));
            __m128 h = _mm_add_ps(_mm256_castps256_ps128(_mm256_add_ps(s0, s1)),
                                  _mm256_extractf128_ps(_mm256_add_ps(s0, s1), 1));
            h = _mm_add_ps(h, _mm_movehl_ps(h, h));
            return _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps(h, h, 1)));
        };
        const float* W2 = P + oW2 + st * L3 * A0;
        for (int m = 0; m < L3; ++m)
        {
            const float c = clip01(P[oB2 + st * L3 + m] + dot(W2 + m * A0, a, A0));
            a[A0 + m] = c * c, a[A0 + L3 + m] = c;
        }
        const float* W3   = P + oW3 + st * Out * AAll;
        const float  skip = z0[L2 - 1] + (psq[0] - psq[1]) / 2;
        float        logit[Out];
        for (int o = 0; o < Out; ++o)
            logit[o] = P[oB3 + st * Out + o] + dot(W3 + o * AAll, a, AAll) + (o == 0 ? skip : o == 2 ? -skip : 0);
        const float mx = std::max({logit[0], logit[1], logit[2]});
        const float e0 = std::exp(logit[0] - mx), e1 = std::exp(logit[1] - mx), e2 = std::exp(logit[2] - mx);
        const float v  = (e0 - e2) / (e0 + e1 + e2);
        if (config.check)
        {
            const float r = reference(p);
            checkMax = std::max(checkMax, double(std::abs(r - v))), ++checked;
        }
        return v;
    }

    // The trainer's own path, for check mode: the position as a training record.
    float reference(const Position& p) {
        Train::Pos tp;
        Train::encode(p, tp);
        NetModel::Sample s;
        NetModel::make_sample(Train::record(tp), 1, s);
        NetModel::Work w;
        NetModel::run(net->data(), nullptr, s, w);
        return NetModel::value(w);
    }

    // Values the new node i at position p, for its side to move. Its moves and
    // priors wait for a second visit (expand_children), as in the engine:
    // most leaves are never visited again.
    float expand(int i, Position& p, int parent) {
        Move      list[MAX_MOVES];
        const int n = int(generate<ALL>(p, list) - list);
        if (const int t = terminal(p, n); t != 2)
        {
            nodes[i].exact = true;
            return nodes[i].v = float(t);
        }
        if (!net)
            return nodes[i].v = 0;
        first_layers(i, p, parent);
        const u64 key = value_key(p, netNumber);
        float     v, unused;
        if (Values.probe(key, v, unused))
        {
            ++hits;
            if (config.check)
                hitMax = std::max(hitMax, double(std::abs(v - evaluate(i, p))));
            return nodes[i].v = v;
        }
        ++evals;
        Values.store(key, v = evaluate(i, p), 0);
        return nodes[i].v = v;
    }

    // Node i's moves with their priors, highest first (as the engine: below
    // the root, only the first unvisited move can be selected).
    void expand_children(int i, Position& p) {
        Move      list[MAX_MOVES];
        float     prior[MAX_MOVES];
        int       order[MAX_MOVES];
        const int n = int(generate<ALL>(p, list) - list);
        policy_priors(p, list, n, prior);
        for (int a = 0; a < n; ++a)  // a stable insertion sort
        {
            int k = a;
            for (; k > 0 && prior[a] > prior[order[k - 1]]; --k)
                order[k] = order[k - 1];
            order[k] = a;
        }
        nodes[i].edge0 = int(edges.size()), nodes[i].edges = n;
        for (int k = 0; k < n; ++k)
            edges.push_back({list[order[k]], prior[order[k]]});
    }

    // Node i (not yet exact, position p) proven from its children: won if a
    // move leads to a lost position (by the shortest such), otherwise the best
    // result once every move's is exact (the longest way to it).
    bool prove(int i, Position& p) {
        Node& node = nodes[i];
        if (node.exact || !node.edges)
            return node.exact;
        float best = -2;
        int   bestPlies = 0;
        bool  all = true;
        for (int a = 0; a < node.edges; ++a)
        {
            const int c = edges[node.edge0 + a].child;
            if (c < 0 || !nodes[c].exact)
            {
                all = false;
                continue;
            }
            const float val   = -nodes[c].v;
            const int   plies = nodes[c].plies + 1;
            if (val > best || (val == best && (val == 1 ? plies < bestPlies : plies > bestPlies)))
                best = val, bestPlies = plies;
        }
        if (best < 1 && !all)
            return false;
        node.exact = true, node.v = best, node.plies = short(std::min(bestPlies, 32767));
        ++proofs;
        if (config.check && node.plies <= 3)
        {
            ++proofsChecked;
            if (minimax(p, node.plies) != int(best))
                std::fprintf(stderr, "check: wrong proof %s value %g plies %d\n", p.fen().c_str(), best, node.plies);
        }
        return true;
    }

    // Check mode: the exact result for the side to move from every move to the
    // given depth, by the same rules as terminal(); 2 when not decided there.
    int minimax(Position& p, int depth) {
        Move      list[MAX_MOVES];
        const int n = int(generate<ALL>(p, list) - list);
        if (const int t = terminal(p, n); t != 2)
            return t;
        if (!depth)
            return 2;
        int  best = -2;
        bool all  = true;
        for (int k = 0; k < n; ++k)
        {
            p.do_move(list[k]);
            const int r = minimax(p, depth - 1);
            p.undo_move(list[k]);
            if (r == 2)
                all = false;
            else
                best = std::max(best, -r);
        }
        return best == 1 || all ? best : 2;
    }

    // The engine's selection (search.cpp, Engine::select, same parameters):
    // PUCT, Q in [-1, 1], unvisited moves at the first-play urgency reduced
    // by the policy mass visited; a proven win is taken at once.
    int select(int i) {
        const Node& node   = nodes[i];
        const Edge* e      = &edges[node.edge0];
        const int   n      = node.visits;
        const float base   = float(param(CPuctBase));
        const float puct   = (paramf(CPuct, 1000) + paramf(CPuctFactor, 1000) * std::log((n + base) / base))
                         * std::sqrt(float(std::max(1, n - 1)));
        float       visited = 0, score[MAX_MOVES];
        bool        open[MAX_MOVES];
        int end = node.edges;
        for (int a = 0; a < end; ++a)
        {
            const int c = e[a].child;
            open[a]     = c < 0 || !nodes[c].visits;
            if (open[a])
            {
                score[a] = puct * e[a].prior;
                if (i)  // children fill a prefix of the moves, by prior (the root's has noise)
                    end = a + 1;
                continue;
            }
            const Node& ch = nodes[c];
            if (ch.exact && ch.v == -1)
                return node.edge0 + a;
            visited += e[a].prior;
            score[a] = (ch.exact ? -ch.v : ch.sum / ch.visits) + puct * e[a].prior / (1 + ch.visits);
        }
        const float q   = n ? -node.sum / n : node.v;  // for the side to move here
        const float fpu = q - paramf(FpuReduction, 1000) * std::sqrt(visited);
        int         best = 0;
        float       bestScore = -1e30f;
        for (int a = 0; a < end; ++a)
        {
            const float sc = open[a] ? fpu + score[a] : score[a];
            if (sc > bestScore) bestScore = sc, best = a;
        }
        return node.edge0 + best;
    }

    // One simulation through root edge `first`.
    void simulate(int first) {
        int               path[256], depth = 0, edge = first;
        Move              moves[256];
        float             v;
        bool              expanded = false;
        path[depth++] = 0;
        for (;;)
        {
            const Move m = edges[edge].move;
            game->do_move(m);
            moves[depth - 1] = m;
            if (edges[edge].child < 0)
            {
                if (net)
                    Values.prefetch(value_key(*game, netNumber));  // read while the moves and priors are made
                const int c = int(nodes.size());
                nodes.emplace_back();
                edges[edge].child = c;
                path[depth++]     = c;
                v                 = expand(c, *game, path[depth - 2]);
                expanded          = true;
                break;
            }
            const int c   = edges[edge].child;
            path[depth++] = c;
            if (nodes[c].exact || depth >= 255)
            {
                v = nodes[c].v;
                break;
            }
            if (!nodes[c].edges)  // a second visit (or its children were pruned): its moves
                expand_children(c, *game);
            edge = select(c);
        }
        // A proof can change only above a node that became exact in this simulation.
        bool newlyExact = expanded && nodes[path[depth - 1]].exact;
        for (int d = depth - 1; d >= 0; --d)  // v: for the side to move at path[d], the game's position
        {
            Node& node = nodes[path[d]];
            if (newlyExact && d < depth - 1)
                newlyExact = prove(path[d], *game);
            if (node.exact)
                v = node.v;  // the proven value replaces the estimate from here up
            node.visits++;
            node.sum -= v;
            v = -v;
            if (d)
                game->undo_move(moves[d - 1]);
        }
        depthSum += depth - 1, ++simCount, depthMax = std::max(depthMax, depth - 1);
    }

    // The move to play (the position has more than one legal move); writes
    // the improved policy.
    Move search() {
        if (nodes.empty())
        {
            nodes.assign(1, Node{});
            edges.clear();
            expand(0, *game, -1);
        }
        else if (net)  // a kept subtree: its root's first layers anew, so rounding cannot build up
            first_layers(0, *game, -1);
        if (!nodes[0].edges)
            expand_children(0, *game);
        const int n  = nodes[0].edges;
        Edge*     e0 = &edges[nodes[0].edge0];
        {  // Dirichlet noise on the root's priors (the root's edges are dropped after the move)
            std::gamma_distribution<float> gamma(0.3f, 1);
            float noise[MAX_MOVES], sum = 0;
            for (int a = 0; a < n; ++a) sum += noise[a] = gamma(rng);
            for (int a = 0; a < n && sum > 0; ++a)
                e0[a].prior = (1 - config.noise) * e0[a].prior + config.noise * noise[a] / sum;
        }
        for (int s = nodes[0].visits; s < config.sims && !nodes[0].exact; ++s)  // topped up: a kept subtree's visits count
        {
            if (nodes.size() >= size_t(treeNodes))  // full: half is kept, as Tree::prune
                compact(0, treeNodes / 2);
            simulate(select(0));
        }
        e0 = &edges[nodes[0].edge0];
        auto visits = [&](int a) { return e0[a].child >= 0 ? nodes[e0[a].child].visits : 0; };
        // A proven win is played (the shortest); a proven loss only when every move loses.
        auto result = [&](int a) {  // for the side to move: 1 won, -1 lost, 0 otherwise
            const int c = e0[a].child;
            return c >= 0 && nodes[c].exact ? int(-nodes[c].v) : 0;
        };
        int best = -1;
        for (int a = 0; a < n; ++a)
            if (result(a) == 1 && (best < 0 || nodes[e0[a].child].plies < nodes[e0[best].child].plies))
                best = a;
        if (best < 0)
        {
            bool anyOpen = false;
            for (int a = 0; a < n; ++a) anyOpen |= result(a) != -1;
            auto allowed = [&](int a) { return !anyOpen || result(a) != -1; };
            float w[MAX_MOVES];  // the most visited
            for (int a = 0; a < n; ++a) w[a] = allowed(a) ? visits(a) + 1e-3f * e0[a].prior : 0;
            best = int(std::max_element(w, w + n) - w);
        }

        int sumN = 0;
        for (int a = 0; a < n; ++a) sumN += visits(a);
        out.insert(out.end(), {0xFFF4, u16(n)});
        for (int a = 0; a < n; ++a)
            out.insert(out.end(), {e0[a].move.raw(), u16(std::lround(sumN ? 65535.0 * visits(a) / sumN : 65535.0 * e0[a].prior))});
        return e0[best].move;
    }

    // After move m at the root: keep its subtree as the next search's tree
    // (its visits and values stay valid), or start afresh. As the engine's
    // Tree::prune, at most `sims` nodes (and half the tree's budget) are kept.
    void advance(Move m) {
        int child = -1;
        if (!nodes.empty())
            for (int a = 0; a < nodes[0].edges; ++a)
                if (edges[nodes[0].edge0 + a].move == m)
                    child = edges[nodes[0].edge0 + a].child;
        if (!config.reuse || child < 0 || !nodes[child].edges)
        {
            nodes.clear(), edges.clear();
            return;
        }
        compact(child, size_t(std::min(config.sims, treeNodes / 2)));
    }

    // The tree below `child` becomes the whole tree, with at most `keep` nodes:
    // the children of nodes with fewer visits than a threshold are dropped, the
    // smallest threshold that suffices; such nodes keep their statistics and
    // are expanded again when a simulation reaches them.
    void compact(int child, size_t keep) {
        n2.clear(), e2.clear(), f2.clear(), a2.clear();  // they keep their memory, as do the swapped ones
        int threshold = 0;
        {
            std::vector<int> parentVisits, stack{child};  // of every node below the new root
            while (!stack.empty())
            {
                const Node& n = nodes[stack.back()];
                stack.pop_back();
                for (int a = 0; a < n.edges; ++a)
                    if (const int c = edges[n.edge0 + a].child; c >= 0)
                        parentVisits.push_back(n.visits), stack.push_back(c);
            }
            const size_t cap = std::max<size_t>(1, keep - 1);
            if (parentVisits.size() > cap)
            {
                std::nth_element(parentVisits.begin(), parentVisits.begin() + cap, parentVisits.end(), std::greater<int>());
                threshold = parentVisits[cap] + 1;
            }
        }
        auto copy = [&](auto&& self, int old) -> int {
            const int i = int(n2.size());
            n2.push_back(nodes[old]);
            if (net)
            {
                f2.push_back(feats[old]);
                a2.insert(a2.end(), acc(old, WHITE), acc(old, WHITE) + 2 * L1);
            }
            const int e0 = int(e2.size()), n = old == child || nodes[old].visits >= threshold ? nodes[old].edges : 0;
            n2[i].edge0  = e0, n2[i].edges = n;
            for (int a = 0; a < n; ++a)
                e2.push_back(edges[nodes[old].edge0 + a]);
            for (int a = 0; a < n; ++a)
                if (const int c = edges[nodes[old].edge0 + a].child; c >= 0)
                {
                    const int nc = self(self, c);
                    e2[e0 + a].child = nc;
                }
            return i;
        };
        copy(copy, child);
        nodes.swap(n2), edges.swap(e2), feats.swap(f2), accs.swap(a2);
    }

    void play(std::mutex& outMutex) {
        nodes.clear(), edges.clear();
        {
            std::lock_guard<std::mutex> hold(NetMutex);
            net = std::atomic_load(&CurrentNet), netNumber = NetNumber;
        }
        const int number = std::uniform_int_distribution<int>(0, 99)(rng) < config.frcPct
                           ? std::uniform_int_distribution<int>(0, 959)(rng) : 518;
        game->set(chess960_fen(number), number != 518);
        // Double Chess960: black's back rank from its own start position.
        const int numberB = number == 518 ? 518 : std::uniform_int_distribution<int>(0, 959)(rng);
        if (numberB != number)
            game->set(Train::chess960_fen(number, numberB), true);
        out.assign({0xFFF0, u16(number)});
        if (numberB != number)
            out.insert(out.end(), {0xFFF5, u16(numberB)});
        int result;  // for the side to move at the end
        for (;;)
        {
            Move      list[MAX_MOVES];
            const int n = int(generate<ALL>(*game, list) - list);
            if ((result = terminal(*game, n)) != 2)
                break;
            const Move move = n == 1 ? list[0] : search();
            out.insert(out.end(), {0xFFF2, move.raw()});
            advance(move);
            game->do_move(move);
        }
        if (config.check)
            std::fprintf(stderr,
                         "check: %llu leaves, largest difference to the reference %.3g; %llu cached values"
                         " (largest difference %.3g), %llu evaluated; %llu proofs, %llu checked\n",
                         (unsigned long long) checked, checkMax, (unsigned long long) hits, hitMax,
                         (unsigned long long) evals, (unsigned long long) proofs, (unsigned long long) proofsChecked);
        const int white = game->side_to_move() == WHITE ? result : -result;
        out.insert(out.end(), {0xFFF3, u16(white + 1)});
        std::lock_guard<std::mutex> hold(outMutex);
        std::fwrite(out.data(), 2, out.size(), stdout);
        std::fflush(stdout);
    }
};

}  // namespace

// The Chess960 start position number n (0..959, Scharnagl numbering; 518 is
// the standard one), as a FEN with Shredder castling (rook files).
std::string chess960_fen(int n) {
    char rank[9] = "........";
    auto place = [&](int k, char piece) {  // in the k-th empty square
        for (int f = 0; f < 8; ++f)
            if (rank[f] == '.' && k-- == 0)
            {
                rank[f] = piece;
                return;
            }
    };
    rank[2 * (n % 4) + 1] = 'B', n /= 4;
    rank[2 * (n % 4)] = 'B', n /= 4;
    place(n % 6, 'Q'), n /= 6;
    static const int knights[10][2] = {{0, 1}, {0, 2}, {0, 3}, {0, 4}, {1, 2}, {1, 3}, {1, 4}, {2, 3}, {2, 4}, {3, 4}};
    place(knights[n][1], 'N'), place(knights[n][0], 'N');
    place(0, 'R'), place(0, 'K'), place(0, 'R');
    std::string white(rank), black(rank), castling;
    for (auto& c : black)
        c = char(std::tolower(c));
    for (int f = 7; f >= 0; --f)
        if (rank[f] == 'R')
            castling += char('A' + f);
    for (int f = 7; f >= 0; --f)
        if (rank[f] == 'R')
            castling += char('a' + f);
    return black + "/pppppppp/8/8/8/8/PPPPPPPP/" + white + " w " + castling + " - 0 1";
}

void selfplay(const SelfPlayConfig& config) {
    std::fwrite("CHSLSP1\n", 1, 8, stdout);
    Values.resize((size_t(config.valuesMB) << 20) / 16);
    std::mutex       outMutex, loadMutex;
    time_t           policyTime = 0, netTime = 0;
    std::atomic<u64> games{0};
    auto reload = [&] {  // the policy table and the network, when their files changed
        std::lock_guard<std::mutex> hold(loadMutex);
        struct stat sb;
        if (!config.policyFile.empty() && !stat(config.policyFile.c_str(), &sb) && sb.st_mtime != policyTime)
        {
            const bool loaded = load_policy_table(config.policyFile);
            policyTime        = sb.st_mtime;
            std::cerr << "info string game " << games << (loaded ? ": policy loaded from " : ": policy unreadable: ")
                      << config.policyFile << std::endl;
        }
        if (!config.netFile.empty() && !stat(config.netFile.c_str(), &sb) && sb.st_mtime != netTime)
        {
            Params p = load_net(config.netFile);
            netTime  = sb.st_mtime;
            if (p)
            {
                std::lock_guard<std::mutex> hold(NetMutex);
                std::atomic_store(&CurrentNet, p), ++NetNumber;
            }
            std::cerr << "info string game " << games << (p ? ": network loaded from " : ": network unreadable: ")
                      << config.netFile << std::endl;
        }
    };
    std::vector<std::thread> threads;
    for (int t = 0; t < config.threads; ++t)
        threads.emplace_back([&, t] {
            _mm_setcsr(_mm_getcsr() | 0x8040);  // flush denormals to zero (FTZ, DAZ), as net_train does
            auto player = std::make_unique<Player>(Player{config, std::mt19937_64(config.seed * 0x9E3779B97F4A7C15ull + t)});
            for (u64 g; (g = games++) < config.games || !config.games;)
            {
                reload();
                player->play(outMutex);
                std::cerr << "info string game " << g << ": simulations' depth mean "
                          << double(player->depthSum) / std::max<u64>(1, player->simCount) << " max " << player->depthMax
                          << ", tree " << player->treeNodes << " nodes" << std::endl;
                player->depthSum = player->simCount = 0, player->depthMax = 0;
            }
        });
    for (auto& th : threads)
        th.join();
}

}  // namespace Stockfish

#endif
