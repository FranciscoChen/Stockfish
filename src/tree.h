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
    std::atomic<u32>    inFlight;  // visits in progress
    std::atomic<double> wl;        // mean of win - loss
    std::atomic<float>  d;         // mean draw probability
    u32                 edges;     // first edge of this node's block
    u8                  numEdges;
    std::atomic<u8>     state;
    std::atomic<u8>     proven;
    std::atomic<bool>   pathDependent;  // proof relies on repetition / 50-move history
    std::atomic<bool>   lock;

    void init() {
        n.store(0, std::memory_order_relaxed);
        inFlight.store(0, std::memory_order_relaxed);
        wl.store(0, std::memory_order_relaxed);
        d.store(0, std::memory_order_relaxed);
        edges = numEdges = 0;
        state.store(FRESH, std::memory_order_relaxed);
        proven.store(UNPROVEN, std::memory_order_relaxed);
        pathDependent.store(false, std::memory_order_relaxed);
        lock.store(false, std::memory_order_relaxed);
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
class ValueCache {
   public:
    void resize(usize entries);  // rounded down to a power of two
    void clear();

    bool probe(u64 key, float& x, float& d) const {
        const Entry& e    = table[key & mask];
        const u64    data = e.data.load(std::memory_order_relaxed);
        if ((e.check.load(std::memory_order_relaxed) ^ data) != key)
            return false;
        std::memcpy(&x, &data, 4), std::memcpy(&d, reinterpret_cast<const char*>(&data) + 4, 4);
        return true;
    }
    void store(u64 key, float x, float d) {
        Entry&    e    = table[key & mask];
        u64       data;
        std::memcpy(&data, &x, 4), std::memcpy(reinterpret_cast<char*>(&data) + 4, &d, 4);
        e.check.store(key ^ data, std::memory_order_relaxed);
        e.data.store(data, std::memory_order_relaxed);
    }

   private:
    struct Entry {
        std::atomic<u64> check, data;
    };
    std::unique_ptr<Entry[]> table;
    u64                      mask = 0;
};

class Tree {
   public:
    void resize(usize megabytes);  // the tree and its value cache
    void clear();                  // the tree only

    ValueCache values;

    Node& root() { return nodes[rootIndex]; }
    Node& node(u32 i) { return nodes[i]; }
    Edge* edges(const Node& n) { return &edgePool[n.edges]; }

    // 0 when the arena is exhausted.
    u32 new_node();
    u32 new_edges(int count);
    bool full() const {
        return nodeTop.load(std::memory_order_relaxed) + 1 >= nodeCapacity
            || edgeTop.load(std::memory_order_relaxed) + MAX_MOVES >= edgeCapacity;
    }
    usize size() const { return nodeTop.load(std::memory_order_relaxed); }
    usize capacity() const { return nodeCapacity; }

    // Moves the root down the given moves, keeping that subtree and freeing the
    // rest. Returns false, leaving the tree unchanged, if the path is not in it.
    bool advance(const std::vector<Move>& moves);

    // Frees memory until at most `keep` of each arena is in use by dropping the
    // children of every expanded node with fewer visits than a threshold, the
    // smallest that suffices. Such nodes keep their statistics and become
    // EVALUATED, to be expanded again if the search returns. Returns the threshold.
    u32 prune(double keep);

   private:
    void compact(u32 newRoot, u32 minVisits = 0);

    std::unique_ptr<Node[]> nodes;
    std::unique_ptr<Edge[]> edgePool;
    usize                   nodeCapacity = 0, edgeCapacity = 0;
    std::atomic<usize>      nodeTop{1}, edgeTop{1};  // index 0 means "none"
    u32                     rootIndex = 0;
};

}  // namespace Stockfish

#endif
