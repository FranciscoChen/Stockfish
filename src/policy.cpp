// SPDX-License-Identifier: GPL-3.0-or-later
#include "policy.h"

#include <algorithm>
#include <cmath>

#include "params.h"
#include "policy_weights.h"

namespace Stockfish {

static_assert(sizeof(PolicyWeights) == PolicyFeatures::Size);

void policy_priors(const Position& pos, const Move* moves, int n, float* out) {
    const PolicyFeatures features(pos);
    const float          scale = 1.0f / (32 * paramf(PolicyTemp, 100));
    float                best  = -1e9f;

    for (int i = 0; i < n; ++i)
    {
        int sum = 0;
        for (int index : features(moves[i]))
            sum += PolicyWeights[index];
        best = std::max(best, out[i] = sum * scale);
    }

    float total = 0;
    for (int i = 0; i < n; ++i)
        total += out[i] = std::exp(out[i] - best);
    for (int i = 0; i < n; ++i)
        out[i] /= total;
}

}  // namespace Stockfish
