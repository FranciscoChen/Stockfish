// SPDX-License-Identifier: GPL-3.0-or-later
// Integer search parameters, exposed as UCI spin options so SPSA can tune them.
#ifndef PARAMS_H_INCLUDED
#define PARAMS_H_INCLUDED

namespace Stockfish {

struct Param {
    const char* name;
    int         value, min, max;
};

// Defaults for the NNUE: SPSA, 60,000 games at 10+0.1, 2026-12-17 (Satisfice* and MoveOverhead untuned). Policy terms are in centi-nats relative to
// the best quiet move's logit; time terms in percent or milliseconds.
#define CHESSIL_PARAMS(X) \
    X(CPuct, 2178, 0, 10000)            /* x1000 */ \
    X(CPuctBase, 36030, 1, 1000000) \
    X(CPuctFactor, 3972, 0, 20000)      /* x1000 */ \
    X(FpuReduction, 29, 0, 2000)       /* x1000 */ \
    X(PolicyTemp, 146, 10, 500)         /* x100 */ \
    X(AstraPolicyTemp, 135, 10, 500)    /* x100, neural move priors */ \
    X(PolicyBookPlies, 16, 0, 1000)     /* deepest game ply looked up */ \
    X(PolicyBookMix, 50, 0, 100)        /* % weight of a partial book */ \
    X(QSearchPlies, 14, 0, 32) \
    X(TailWeight, 50, 0, 500)           /* x1000 of Q kept for centipawns; 0 disables */ \
    X(TailScale, 500, 50, 3000)         /* pawns, x100 */ \
    X(SmartPruning, 116, 0, 1000)       /* x100; 0 disables */ \
    X(SatisficePct, 40, 5, 100)         /* % of optimum before a settled move may stop; 100 disables */ \
    X(SatisficeMargin, 30, 0, 300)      /* x1000: value drop below expectation still settled */ \
    X(TimeMovesToGo, 5, 2, 100) \
    X(TimeMaxRatio, 275, 100, 1000)     /* maximum / optimum, x100 */ \
    X(MoveOverhead, 10, 0, 5000)        /* ms; raise it on slow connections */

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
