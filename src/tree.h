// SPDX-License-Identifier: GPL-3.0-or-later
// MCTS tree in two fixed arenas (nodes, edges) addressed by 32-bit indices.
// Node statistics follow Lc0's classic search: mean value and draw rate from
// the perspective of the side that moved into the node.
#ifndef TREE_H_INCLUDED
#define TREE_H_INCLUDED

#include <atomic>
#include <cstring>
#include <memory>
#include <vector>

#include "memory.h"
#include "misc.h"
#include "types.h"

namespace Stockfish {

// Game-theoretic result for the side that moved into the node.
enum Proven : u8 {
    UNPROVEN,
    PROVEN_LOSS,
    PROVEN_DRAW,
    PROVEN_WIN
};

enum NodeState : u8 {
    FRESH,      // never evaluated
    EVALUATED,  // valued once; edges and priors wait for a second visit
    EXPANDING,  // one thread is evaluating or expanding it
    EXPANDED    // edges and priors are set
};

struct Edge {
    Move             move;
    u16              prior;  // 1/65535 units
    std::atomic<u32> child;  // 0 until first visited
};

struct Node {
    std::atomic<u32>    n;         // completed visits
    std::atomic<u32>    started;   // completed + in-flight visits for PUCT
    std::atomic<double> wl;        // mean of win - loss
    std::atomic<float>  d;         // mean draw probability
    u32                 edges;     // first edge of this node's block
    u8                  numEdges;
    std::atomic<u8>     state;
    std::atomic<u8>     proven;
    std::atomic<bool>   pathDependent;  // proof relies on repetition / 50-move history
    std::atomic<bool>   lock;
    std::atomic<u8>     mate;         // of a proven win or loss: plies to the mate, 255 if longer or unknown
    Move                qsearchBest;  // the first visit's best capture or evasion, if any

    void init() {
        n.store(0, std::memory_order_relaxed);
        started.store(0, std::memory_order_relaxed);
        wl.store(0, std::memory_order_relaxed);
        d.store(0, std::memory_order_relaxed);
        edges = numEdges = 0;
        state.store(FRESH, std::memory_order_relaxed);
        proven.store(UNPROVEN, std::memory_order_relaxed);
        pathDependent.store(false, std::memory_order_relaxed);
        lock.store(false, std::memory_order_relaxed);
        mate.store(0, std::memory_order_relaxed);
        qsearchBest = Move::none();
    }
    // Value for the side that moved in: the proven result if any, else the mean.
    float q() const {
        const u8 p = proven.load(std::memory_order_relaxed);
        return p == UNPROVEN ? float(wl.load(std::memory_order_relaxed)) : float(int(p) - 2);
    }
};

// Leaf values by position, shared across transpositions and kept across
// moves: a new node whose position was valued anywhere skips its quiescence
// search. The key must cover everything the value depends on. Lock-free: an
// entry counts only if its check word is the key xor the data stored with it.
// Four entries share a 64-byte line, on large pages where the system has them:
// a probe reads one line, which prefetch() can start early. A new key replaces
// an empty entry, else one picked by its own high bits.
class ValueCache {
   public:
    void resize(usize entries);  // rounded down to a power of two, at least 4
    void clear();
    // Non-temporal: a line is read once, and should not evict the networks.
    void prefetch(u64 key) const { Stockfish::prefetch<PrefetchRw::READ, PrefetchLoc::NONE>(&lines[key & mask]); }

    bool probe(u64 key, float& x, float& d) const {
        for (const Entry& e : lines[key & mask].entry)
        {
            const u64 data = e.data.load(std::memory_order_relaxed);
            if ((e.check.load(std::memory_order_relaxed) ^ data) == key)
            {
                std::memcpy(&x, &data, 4), std::memcpy(&d, reinterpret_cast<const char*>(&data) + 4, 4);
                return true;
            }
        }
        return false;
    }
    void store(u64 key, float x, float d) {
        Line& line = lines[key & mask];
        Entry* e   = &line.entry[key >> 62];
        for (Entry& f : line.entry)
        {
            const u64 stored = f.check.load(std::memory_order_relaxed) ^ f.data.load(std::memory_order_relaxed);
            if (stored == key || stored == Empty)
            {
                e = &f;
                break;
            }
        }
        u64 data;
        std::memcpy(&data, &x, 4), std::memcpy(reinterpret_cast<char*>(&data) + 4, &d, 4);
        e->check.store(key ^ data, std::memory_order_relaxed);
        e->data.store(data, std::memory_order_relaxed);
    }

   private:
    static constexpr u64 Empty = ~0ULL;  // check 0, data all ones
    struct Entry {
        std::atomic<u64> check, data;
    };
    struct alignas(64) Line {
        Entry entry[4];
    };
    LargePagePtr<Line[]> lines;
    u64                  mask = 0;  // of line indices
};

// One arena of 8-byte slots: nodes (4 slots) grow up from the bottom, edge
// blocks (1 slot per edge) down from the top, so the hash is full only when
// they meet, whatever the ratio of edges to nodes. Indices are slots or node
// numbers, 0 meaning none; one atomic word holds both tops.
//
// The tree keeps everything reachable from its base, the oldest root still
// held: a later root anywhere below it (forward, back or sideways) is found
// by walking from the base. Pruning keeps only the root's subtree and makes
// the root the base.
class Tree {
   public:
    void resize(usize megabytes);  // the tree and its value cache
    void clear();                  // a single fresh node, base and root

    ValueCache values;

    Node& root() { return node(rootIndex); }
    Node& node(u32 i) { return *reinterpret_cast<Node*>(&arena[4 * usize(i)]); }
    Edge* edges(const Node& n) { return reinterpret_cast<Edge*>(&arena[n.edges]); }

    // 0 when the arena is exhausted.
    u32  new_node();
    u32  new_edges(int count);
    bool full() const { return free_slots() < 4 + MAX_MOVES; }
    int  permille() const { return int(1000 - free_slots() * 1000 / slots); }

    // Makes the node at the end of `path`, played from the base, the root.
    // Returns false, changing nothing, if the tree does not hold it.
    bool reroot(const std::vector<Move>& path);

    // Frees memory until at most `keep` of the arena is in use: drops what the
    // root cannot reach, then the children of every expanded node with fewer
    // visits than a threshold, the smallest that suffices. Such nodes keep
    // their statistics and become EVALUATED, to be expanded again if the
    // search returns. Returns the threshold.
    u32 prune(double keep);

   private:
    struct alignas(64) Line {
        u64 slot[8];
    };
    static_assert(sizeof(Node) == 32 && sizeof(Edge) == 8);

    usize free_slots() const {
        const u64 t = tops.load(std::memory_order_relaxed);
        return std::max<i64>(0, i64(t >> 32) - 4 * i64(u32(t)));
    }
    void compact(u32 minVisits);

    std::unique_ptr<Line[]> lines;
    u64*                    arena = nullptr;
    usize                   slots = 0;
    std::atomic<u64>        tops{0};  // lowest edge slot << 32 | next node number
    u32                     rootIndex = 0, baseIndex = 0;
};

}  // namespace Stockfish

#endif
