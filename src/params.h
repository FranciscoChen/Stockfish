// SPDX-License-Identifier: GPL-3.0-or-later
// Integer search parameters, exposed as UCI spin options so SPSA can tune them.
#ifndef PARAMS_H_INCLUDED
#define PARAMS_H_INCLUDED

namespace Stockfish {

struct Param {
    const char* name;
    int         value, min, max;
};

// Defaults: SPSA, 4,800 games at 5+0.05 with the networks of 2026-12-28, from the values of 41,000 games at 10+0.1. Policy terms are in centi-nats relative to
// the best quiet move's logit; time terms in percent or milliseconds.
#define CHESSIL_PARAMS(X) \
    X(CPuct, 921, 0, 10000)            /* x1000 */ \
    X(CPuctBase, 15554, 1, 1000000) \
    X(CPuctFactor, 3544, 0, 20000)      /* x1000 */ \
    X(FpuReduction, 85, 0, 2000)       /* x1000 */ \
    X(FpuZero, 0, 0, 2)                /* an unvisited move is 1: a draw (AlphaGo Zero), 2: lost (AlphaZero, whose values go from 0 to 1) */ \
    X(Proofs, 1, 0, 1)                 /* 0: finished games are only values and only threefold is a repetition, as in AlphaZero */ \
    X(PolicyTemp, 119, 10, 500)         /* x100 */ \
    X(BookTemp, 177, 10, 500)           /* x100 */ \
    X(PolicyBookPlies, 16, 0, 1000)     /* deepest game ply looked up */ \
    X(PolicyBookMix, 50, 0, 100)        /* % weight of a partial book */ \
    X(QSearchPlies, 16, 0, 32) \
    X(SmartPruning, 290, 0, 1000)       /* x100; 0 disables */ \
    X(SatisficePct, 50, 5, 100)         /* % of optimum before a settled move may stop; 100 disables */ \
    X(SatisficeMargin, 19, 0, 300)      /* x1000: value drop below expectation still settled */ \
    X(TimeMovesToGo, 6, 2, 100) \
    X(TimeMaxRatio, 151, 100, 1000)     /* maximum / optimum, x100 */ \
    X(MoveOverhead, 6, 0, 5000)        /* ms; raise it on slow connections */

enum ParamId {
#define CHESSIL_ENUM(name, value, min, max) name,
    CHESSIL_PARAMS(CHESSIL_ENUM)
#undef CHESSIL_ENUM
      PARAM_NB
};

inline Param params[PARAM_NB] = {
#define CHESSIL_INIT(name, value, min, max) {#name, value, min, max},
  CHESSIL_PARAMS(CHESSIL_INIT)
#undef CHESSIL_INIT
};

inline int   param(ParamId p) { return params[p].value; }
inline float paramf(ParamId p, float scale) { return float(params[p].value) / scale; }

}  // namespace Stockfish

#endif
