// SPDX-License-Identifier: GPL-3.0-or-later
#include "pair_eval.h"
#include "astra/stack.h"
#include <algorithm>
#include <cmath>
#include <vector>
constexpr std::size_t AstraPairSize = 285760;
extern "C" const std::uint8_t AstraPairBytes[AstraPairSize];
asm(".pushsection .rodata\n.balign 64\n.global AstraPairBytes\nAstraPairBytes:\n.incbin \"astra/pair.bin\"\n.popsection\n");
namespace Stockfish {
namespace {
const astra63::PairWeights* weights() {
    static const auto w = [] {
        auto p = std::make_unique<astra63::PairWeights>();
        astra63::check(p->decode(AstraPairBytes, AstraPairSize), "bad pair");
        return p; }();
    return w.get();
}
}
struct PairEval::Impl {
    std::vector<Net::Board> boards{MAX_PLY + 12};
    std::vector<astra63::PairState> states{MAX_PLY + 12};
    std::vector<char> ready = std::vector<char>(MAX_PLY + 12);
    int depth = 0;
    void set(int i, const Position& pos) {
        Net::Board& b = boards[i];
        b.stm = pos.side_to_move(), b.rule50 = std::min(pos.rule50_count(), 127), b.occ = pos.pieces();
        for (Color c : {WHITE, BLACK}) for (PieceType t = PAWN; t <= KING; ++t) b.by[c][t] = pos.pieces(c, t);
        ready[i] = 0;
    }
};
PairEval::PairEval() : impl(std::make_unique<Impl>()) {}
PairEval::~PairEval() = default;
void PairEval::reset(const Position& pos) { impl->depth = 0, impl->set(0, pos); }
void PairEval::push(const Position& pos) { impl->set(++impl->depth, pos); }
void PairEval::pop() { --impl->depth; }
int PairEval::value(const Position& pos) {
    Impl& m = *impl;
    const auto pair = weights()->pair();
    int j = m.depth;
    while (j >= 0 && !m.ready[j]) --j;
    if (j < 0) pair.rebuild(m.states[0], m.boards[0]), m.ready[0] = 1, j = 0;
    if (j < m.depth) pair.advance(m.states[m.depth], m.states[j], m.boards[j], m.boards[m.depth]), m.ready[m.depth] = 1;
    Net::Board& b = m.boards[m.depth];
    b.stm = pos.side_to_move(), b.rule50 = std::min(pos.rule50_count(), 127);  // a null move changes only these
    const auto o = pair.eval(b, m.states[m.depth]);
    const auto  w = o.wdl(astra63::Split);
    const float x = .5f * std::log((w.win + .5f * w.draw + 1e-7f) / (w.loss + .5f * w.draw + 1e-7f));
    return int(std::lround(std::clamp(1170 * x, -8000.f, 8000.f)));
}
}
