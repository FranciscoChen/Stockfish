// SPDX-License-Identifier: GPL-3.0-or-later
#include "astra_eval.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "astra/board.h"

constexpr std::size_t AstraValueSize = 1159264;
extern "C" const unsigned char AstraValueBytes[AstraValueSize + 1];
asm(".pushsection .rodata\n.balign 64\n.global AstraValueBytes\nAstraValueBytes:\n"
    ".incbin \"astra/value.bin\"\n.if (. - AstraValueBytes) != 1159264\n.error \"wrong Astra value size\"\n.endif\n.byte 0\n.popsection\n");

namespace Stockfish {
namespace {
// Stockfish units per unit of the logit.
constexpr int Scale = 1050;

// The file: every table, then for each of the 8 sets its layers, output weights and bias.
const trial::ValueWeights& weights() {
    static const auto w = [] {
        auto  n    = std::make_unique<trial::ValueWeights>();
        auto* p    = AstraValueBytes;
        auto  take = [&](void* to, std::size_t k) { std::memcpy(to, p, k), p += k; };
        take(n->piece, sizeof n->piece), take(n->opponent, sizeof n->opponent);
        take(n->pair, offsetof(trial::ValueWeights, site) + sizeof n->site - offsetof(trial::ValueWeights, pair));
        take(n->source, sizeof n->source);
        for (auto& s : n->stage)
        {
            take(s.first.weight, sizeof s.first.weight), take(s.first.bias, sizeof s.first.bias);
            for (auto& d : s.deep)
                take(d.weight, sizeof d.weight), take(d.bias, sizeof d.bias);
            take(s.out, sizeof s.out), take(&s.bias, 4);
        }
        if (p != AstraValueBytes + AstraValueSize)
            std::abort();
        return n;
    }();
    return *w;
}
}  // namespace

// Boards are brought up to date in one step from the deepest ready ply above.
// A null move changes no piece and needs no ply of its own.
struct AstraEval::Impl {
    std::vector<trial::State> states = std::vector<trial::State>(MAX_PLY + 12);
    std::vector<char>         ready  = std::vector<char>(MAX_PLY + 12);
    trial::Context            context;
    int                       depth = 0;
};

AstraEval::AstraEval() :
    impl(std::make_unique<Impl>()) {}
AstraEval::~AstraEval() = default;
void AstraEval::reset() { impl->depth = 0, impl->ready[0] = 0; }
void AstraEval::push() { impl->ready[++impl->depth] = 0; }
void AstraEval::pop() { --impl->depth; }

int AstraEval::logit(const Position& pos) {
    static const trial::ValueWeights& w = weights();
    Impl&                             m = *impl;
    if (!m.ready[m.depth])
    {
        int j = m.depth - 1;
        while (j >= 0 && !m.ready[j])
            --j;
        w.advance(m.states[m.depth], j < 0 ? nullptr : &m.states[j], pos);
        m.ready[m.depth] = 1;
    }
    return w.evaluate(m.states[m.depth], pos, m.context);
}

Value AstraEval::evaluate(const Position& pos) {
    const int v = int(i64(logit(pos)) * Scale / 8192);
    return std::clamp(v, VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1);
}
}  // namespace Stockfish
