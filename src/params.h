// SPDX-License-Identifier: GPL-3.0-or-later
// Integer search parameters, exposed as UCI spin options so SPSA can tune them.
#ifndef PARAMS_H_INCLUDED
#define PARAMS_H_INCLUDED

namespace Stockfish {

struct Param {
    const char* name;
    int         value, min, max;
};

// Defaults: PUCT and FPU from Lc0; policy terms are in centi-nats relative to
// the best quiet move's logit; time terms in percent or milliseconds.
#define CHESSIL_PARAMS(X) \
    X(CPuct, 1745, 0, 10000)            /* x1000 */ \
    X(CPuctBase, 38739, 1, 1000000) \
    X(CPuctFactor, 3894, 0, 20000)      /* x1000 */ \
    X(FpuReduction, 330, 0, 2000)       /* x1000 */ \
    X(PolicyTemp, 100, 10, 500)         /* x100 */ \
    X(PolicyCaptureGood, 150, -1000, 1000) \
    X(PolicyCaptureBad, -150, -1000, 1000) \
    X(PolicyCaptureGain, 25, 0, 200)    /* per pawn of victim value */ \
    X(PolicyPromotion, 200, -1000, 1000) \
    X(PolicyUnderpromotion, -300, -2000, 1000) \
    X(PolicyCheck, 50, -500, 1000) \
    X(QSearchPlies, 16, 0, 32) \
    X(SmartPruning, 133, 0, 1000)       /* x100; 0 disables */ \
    X(TimeMovesToGo, 30, 5, 100) \
    X(TimeMaxRatio, 300, 100, 1000)     /* maximum / optimum, x100 */ \
    X(MoveOverhead, 30, 0, 5000)        /* ms */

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
