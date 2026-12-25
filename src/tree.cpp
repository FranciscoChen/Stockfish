// SPDX-License-Identifier: GPL-3.0-or-later
#include "tree.h"

#include <algorithm>
#include <new>

namespace Stockfish {

void Tree::resize(usize megabytes) {
    // A sixteenth of the hash holds leaf values; the arena takes the rest,
    // addressable by 32-bit slot indices.
    const usize bytes   = megabytes << 20;
    usize       entries = std::max<usize>(bytes / 16 / 16, 1024);  // 16-byte entries
    while (entries & (entries - 1))
        entries &= entries - 1;
    values.resize(entries);
    slots = std::min<usize>((bytes - entries * 16) / sizeof(u64), u32(-1)) & ~usize(7);
    slots = std::max<usize>(slots, 4096);
    lines.reset();
    lines = std::make_unique<Line[]>(slots / 8);
    arena = lines[0].slot;
    clear();
}

void ValueCache::resize(usize entries) {
    while (entries & (entries - 1))
        entries &= entries - 1;
    entries = std::max<usize>(entries, 4);
    lines.reset();
    lines = make_unique_large_page<Line[]>(entries / 4);
    mask  = entries / 4 - 1;
    clear();
}

void ValueCache::clear() {
    for (u64 i = 0; i <= mask; ++i)
        for (Entry& e : lines[i].entry)
            e.check.store(0, std::memory_order_relaxed), e.data.store(~0ULL, std::memory_order_relaxed);
}

void Tree::clear() {
    tops      = u64(slots) << 32 | 1;  // node 0 means none
    rootIndex = baseIndex = new_node();
}

u32 Tree::new_node() {
    u64 t = tops.load(std::memory_order_relaxed);
    do
        if (4 * (u64(u32(t)) + 1) > t >> 32)
            return 0;
    while (!tops.compare_exchange_weak(t, t + 1, std::memory_order_relaxed));
    Node* n = new (&arena[4 * usize(u32(t))]) Node;
    n->init();
    return u32(t);
}

u32 Tree::new_edges(int count) {
    u64 t = tops.load(std::memory_order_relaxed);
    do
        if (i64(t >> 32) - count < 4 * i64(u32(t)))
            return 0;
    while (!tops.compare_exchange_weak(t, t - (u64(count) << 32), std::memory_order_relaxed));
    const u32 first = u32(t >> 32) - count;
    for (int k = 0; k < count; ++k)
        new (&arena[first + k]) Edge;
    return first;
}

bool Tree::reroot(const std::vector<Move>& path) {
    u32 r = baseIndex;
    for (Move m : path)
    {
        Node& n = node(r);
        if (n.state != EXPANDED)
            return false;
        const Edge* e     = edges(n);
        const Edge* found = std::find_if(e, e + n.numEdges, [m](const Edge& x) { return x.move == m; });
        if (found == e + n.numEdges || !found->child)
            return false;
        r = found->child;
    }
    if (r == rootIndex)
        return true;
    rootIndex = r;

    // Repetition and 50-move proofs are relative to the root (Stockfish's rule:
    // two-fold inside the search, three-fold with the game before it).
    std::vector<u32> stack{r};
    while (!stack.empty())
    {
        Node& n = node(stack.back());
        stack.pop_back();
        if (n.pathDependent)
            n.proven = UNPROVEN, n.pathDependent = false;
        if (n.state == EXPANDED)
            for (int k = 0; k < n.numEdges; ++k)
                if (const u32 c = edges(n)[k].child)
                    stack.push_back(c);
    }
    return true;
}

u32 Tree::prune(double keep) {
    // Visit counts fall along every path, so truncating the nodes below a
    // threshold frees exactly the nodes whose parent is below it, and their edges.
    constexpr u32    Buckets = 1 << 16;
    std::vector<u64> freed(Buckets);  // slots freed, by the visits of the truncated node
    std::vector<u32> stack{rootIndex};
    u64              used = 0;
    while (!stack.empty())
    {
        const Node& n    = node(stack.back());
        const bool  root = stack.back() == rootIndex;
        stack.pop_back();
        used += 4;
        if (n.state != EXPANDED)
            continue;
        used += n.numEdges;
        u64& f = freed[std::min<u32>(n.n, Buckets - 1)];
        f += root ? 0 : n.numEdges;
        for (int k = 0; k < n.numEdges; ++k)
            if (const u32 c = edges(n)[k].child)
                stack.push_back(c), f += root ? 0 : 4;
    }

    u32 threshold = 0;
    while (threshold < Buckets && used > keep * slots)
        used -= freed[threshold++];
    compact(threshold);
    return threshold;
}

// Keeps the root's subtree, truncated below `minVisits`. Nodes slide down
// and edge blocks up, each in its stored order, so every copy moves data
// away from the other stack or onto itself and the work happens in place.
void Tree::compact(u32 minVisits) {
    const u32        top = u32(tops.load());
    std::vector<u32> map(top, 0);
    std::vector<u32> stack{rootIndex};
    while (!stack.empty())
    {
        const u32 i = stack.back();
        Node&     n = node(i);
        stack.pop_back();
        map[i] = 1;
        if (n.state == EXPANDED && i != rootIndex && n.n < minVisits)
            n.state = EVALUATED, n.numEdges = 0;
        if (n.state == EXPANDED)
            for (int k = 0; k < n.numEdges; ++k)
                if (const u32 c = edges(n)[k].child)
                    stack.push_back(c);
    }

    u32                              kept = 1;
    std::vector<std::pair<u32, u32>> blocks;  // (old first slot, node)
    for (u32 i = 1; i < top; ++i)
        if (map[i])
        {
            map[i] = kept++;
            if (node(i).state == EXPANDED)
                blocks.emplace_back(node(i).edges, i);
        }

    std::sort(blocks.rbegin(), blocks.rend());
    u32 bottom = u32(slots);
    for (auto [first, i] : blocks)
    {
        Node& n = node(i);
        bottom -= n.numEdges;
        for (int k = n.numEdges - 1; k >= 0; --k)  // upward: copy from the end
        {
            const Edge& from  = *reinterpret_cast<Edge*>(&arena[first + k]);
            const Move  move  = from.move;
            const u16   prior = from.prior;
            const u32   c     = from.child;
            Edge&       to    = *new (&arena[bottom + k]) Edge;
            to.move           = move;
            to.prior          = prior;
            to.child.store(c ? map[c] : 0, std::memory_order_relaxed);
        }
        n.edges = bottom;
    }

    for (u32 i = 1; i < top; ++i)
        if (map[i] && map[i] != i)
        {
            Node& from = node(i);
            Node& to   = *new (&arena[4 * usize(map[i])]) Node;
            to.init();
            to.n.store(from.n.load());
            to.wl.store(from.wl.load());
            to.d.store(from.d.load());
            to.edges    = from.edges;
            to.numEdges = from.numEdges;
            to.state.store(from.state.load());
            to.proven.store(from.proven.load());
            to.mate.store(from.mate.load());
            to.pathDependent.store(from.pathDependent.load());
            to.qsearchBest = from.qsearchBest;
        }
        else if (map[i])
            node(i).inFlight = 0, node(i).lock = false;

    rootIndex = baseIndex = 1;
    tops                  = u64(bottom) << 32 | kept;
}

}  // namespace Stockfish
