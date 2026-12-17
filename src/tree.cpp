// SPDX-License-Identifier: GPL-3.0-or-later
#include "tree.h"

#include <algorithm>

namespace Stockfish {

namespace {
// Edges reserved per node. Only revisited nodes get edges: bench trees
// average 11 per node, at most 19 in any position.
constexpr usize EdgesPerNode = 20;
}

void Tree::resize(usize megabytes) {
    const usize bytes = megabytes << 20;
    nodeCapacity      = std::max<usize>(bytes / (sizeof(Node) + EdgesPerNode * sizeof(Edge)), 1024);
    edgeCapacity      = nodeCapacity * EdgesPerNode;
    nodes.reset();
    edgePool.reset();
    nodes    = std::make_unique<Node[]>(nodeCapacity);
    edgePool = std::make_unique<Edge[]>(edgeCapacity);
    clear();
}

void Tree::clear() {
    nodeTop   = 1;
    edgeTop   = 1;
    rootIndex = new_node();
}

u32 Tree::new_node() {
    const usize i = nodeTop.fetch_add(1, std::memory_order_relaxed);
    if (i >= nodeCapacity)
        return 0;
    nodes[i].init();
    return u32(i);
}

u32 Tree::new_edges(int count) {
    const usize i = edgeTop.fetch_add(count, std::memory_order_relaxed);
    return i + count <= edgeCapacity ? u32(i) : 0;
}

bool Tree::advance(const std::vector<Move>& moves) {
    u32 r = rootIndex;
    for (Move m : moves)
    {
        Node& n = nodes[r];
        if (n.state != EXPANDED)
            return false;
        const Edge* e = &edgePool[n.edges];
        const Edge* found = std::find_if(e, e + n.numEdges, [m](const Edge& x) { return x.move == m; });
        if (found == e + n.numEdges || !found->child)
            return false;
        r = found->child;
    }
    if (r != rootIndex)
        compact(r);
    return true;
}

// Slides the kept subtree to the front of both arenas. Nodes and edge blocks
// keep their relative order, so every copy moves data to a lower or equal
// index and the work happens in place.
void Tree::compact(u32 newRoot) {
    const usize      top = std::min(nodeTop.load(), nodeCapacity);
    std::vector<u32> map(top, 0);
    std::vector<u32> stack{newRoot};
    while (!stack.empty())
    {
        const u32 i = stack.back();
        stack.pop_back();
        map[i] = 1;
        if (nodes[i].state == EXPANDED)
            for (int k = 0; k < nodes[i].numEdges; ++k)
                if (u32 c = edgePool[nodes[i].edges + k].child)
                    stack.push_back(c);
    }

    u32                                kept = 1;
    std::vector<std::pair<u32, u32>> blocks;  // (old edge offset, node)
    for (u32 i = 1; i < top; ++i)
        if (map[i])
        {
            map[i] = kept++;
            if (nodes[i].state == EXPANDED)
                blocks.emplace_back(nodes[i].edges, i);
        }

    std::sort(blocks.begin(), blocks.end());
    u32 edgeNext = 1;
    for (auto [offset, i] : blocks)
    {
        for (int k = 0; k < nodes[i].numEdges; ++k)
        {
            const Edge& from = edgePool[offset + k];
            Edge&       to   = edgePool[edgeNext + k];
            const u32   c    = from.child;
            to.move          = from.move;
            to.prior         = from.prior;
            to.child         = c ? map[c] : 0;
        }
        nodes[i].edges = edgeNext;
        edgeNext += nodes[i].numEdges;
    }

    for (u32 i = 1; i < top; ++i)
        if (map[i])
        {
            Node& from = nodes[i];
            Node& to   = nodes[map[i]];
            to.n       = from.n.load();
            to.inFlight = 0;
            to.wl      = from.wl.load();
            to.d       = from.d.load();
            to.edges   = from.edges;
            to.numEdges = from.numEdges;
            to.state   = from.state.load();
            to.lock    = false;
            // Repetition and 50-move outcomes depend on the path from the old root.
            if (from.pathDependent)
            {
                to.proven        = UNPROVEN;
                to.pathDependent = false;
            }
            else
                to.proven = from.proven.load();
        }

    rootIndex = 1;
    nodeTop   = kept;
    edgeTop   = edgeNext;
}

}  // namespace Stockfish
