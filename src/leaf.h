// SPDX-License-Identifier: GPL-3.0-or-later
// Leaf evaluation: a quiescence search over the Astra pair's win/draw/loss
// (the value net phase 2 trains), or over Stockfish's NNUE mapped to WDL.
#ifndef LEAF_H_INCLUDED
#define LEAF_H_INCLUDED

#include <array>
#include <memory>
#include <string>

#include "nnue/network.h"
#include "nnue/nnue_accumulator.h"
#include "position.h"
#include "types.h"
#include "astra/stack.h"

namespace Stockfish {

// Probabilities for the side to move.
struct WDL {
    float w, d, l;
    float q() const { return w - l; }
};

// The Astra pair: contacts then race, as phase 2's astra/pair.bin.
struct AstraWeights {
    astra63::Network contact, race;
    astra63::Pair    pair() const { return {contact, race}; }
};
// The pair leaves are valued by: the embedded one, one loaded from a file
// (UCI AstraPair), or none (<none>: Stockfish's NNUE). False if the file is unusable.
bool load_astra(const std::string& file);
const AstraWeights* astra();

// Material-only dead positions. Two knights can still mate with cooperation.
inline bool insufficient_material(const Position& pos) {
    if (pos.pieces(PAWN, ROOK, QUEEN))
        return false;
    const Bitboard bishops = pos.pieces(BISHOP);
    if (!more_than_one(bishops | pos.pieces(KNIGHT)))
        return true;
    constexpr Bitboard dark = 0xaa55aa55aa55aa55ULL;
    return !pos.pieces(KNIGHT) && (!(bishops & dark) || !(bishops & ~dark));
}

// Only NNUE tracks each move. Astra updates directly between evaluated
// positions, including across undos and changes of branch.
class Leaf {
   public:
    explicit Leaf(const Eval::NNUE::Network& net) : network(net) {}

    void reset(const Position&);
    void do_move(Position& pos, Move m) {
        if (weights)
            pos.do_move(m);
        else
            pos.do_move(m, pos.gives_check(m), accumulators->push(pos));
    }
    void undo_move(Position& pos, Move m) {
        pos.undo_move(m);
        if (!weights)
            accumulators->pop();
    }

    // Quiescence value of pos for the side to move; ply is the distance from
    // the search root and bounds the total depth. When a move beats standing
    // pat, bestChild is the resulting value for the next side to move.
    // A standalone child gets one more ply, so reuse requires an untruncated search.
    WDL evaluate(Position& pos, int ply);
    Move best = Move::none();
    WDL  bestChild{};
    bool childReusable = false;

    u64 qnodes = 0;

    // Captures into tables of up to tbCardinality men are valued exactly, as the
    // tree's nodes are; without rule50, wins beyond the 50-move rule count as wins.
    int  tbCardinality = 0;
    bool rule50        = true;

   private:
    Value qsearch(Position& pos, Value alpha, Value beta, int ply, int qply);
    WDL   qsearch_pair(Position& pos, float alpha, float beta, int ply, int qply);
    WDL   pair_value(const Position& pos);

    // Static Astra values, independent of quiescence bounds and history.
    // The full board, turn and clock disambiguate collisions in the index.
    struct Entry {
        std::array<u8, 32> pieces;
        WDL                value;
        int                turnClock;
    };
    static constexpr int Entries = 2048;

    std::unique_ptr<Entry[]> values;
    Net::Board               previous;
    astra63::PairState       state;
    const AstraWeights*      weights = nullptr;

    const Eval::NNUE::Network&                     network;
    std::unique_ptr<Eval::NNUE::AccumulatorStack>  accumulators;
    std::unique_ptr<Eval::NNUE::AccumulatorCaches> caches;
};

// Stockfish's calibrated cp -> WDL model, for the side to move.
WDL to_wdl(Value v, const Position& pos);

// Key for leaf values: the position and its 50-move count, which evaluate() scales by.
inline u64 value_key(const Position& pos) {
    return pos.key() ^ (u64(pos.rule50_count()) * 0x9E3779B97F4A7C15ULL);
}

}  // namespace Stockfish

#endif
