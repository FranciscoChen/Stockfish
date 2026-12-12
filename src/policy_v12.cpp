// SPDX-License-Identifier: GPL-3.0-or-later
#include "policy_v12.h"

#include <cstdlib>
#include <iostream>
#include <memory>

#include "misc.h"

#if defined(__has_embed)
namespace {
constexpr unsigned char PolicyData[] = {
    #embed "policy-v12-embedded.policy"
};
}
#elif !defined(_MSC_VER) && !defined(__wasm__)
    #define INCBIN_SILENCE_BITCODE_WARNING
    #include "incbin/incbin.h"
INCBIN(EmbeddedV12, "policy-v12-embedded.policy");
#else
    #error V12 requires compiler support for embed or incbin
#endif

void Stockfish::PolicyV12::begin_search(u64 trunkId) {
    spent = 0;
    using Policy::Head;
    static_assert(sizeof(Head) == 1143902);
#if defined(__has_embed)
    static_assert(sizeof(PolicyData) == 16 + sizeof(Head));
    const auto* data = PolicyData;
#else
    if (gEmbeddedV12Size != 16 + sizeof(Head))
    {
        sync_cout << "info string ERROR: Invalid embedded V12 policy size " << gEmbeddedV12Size << sync_endl;
        std::exit(EXIT_FAILURE);
    }
    const auto* data = gEmbeddedV12Data;
#endif
    if (std::memcmp(data, Head::Magic, 8))
    {
        sync_cout << "info string ERROR: Invalid V12 policy header" << sync_endl;
        std::exit(EXIT_FAILURE);
    }

    u64 expected = 0;
    for (int i = 0; i < 8; ++i)
        expected |= u64(data[8 + i]) << (8 * i);
    if (expected != trunkId)
    {
        sync_cout << "info string ERROR: V12 requires NNUE fingerprint " << expected
                  << ", got " << trunkId << sync_endl;
        std::exit(EXIT_FAILURE);
    }

    static const auto weights = [data] {
        auto model    = std::make_unique<Head>();
        auto cursor   = data + 16;
        auto readBias = [&](auto& bias) {
            for (auto& value : bias)
            {
                value = i16(cursor[0] | (cursor[1] << 8));
                cursor += 2;
            }
        };
        auto readLayer = [&](auto& layer) {
            std::memcpy(layer.weights.data(), cursor, sizeof(layer.weights));
            cursor += sizeof(layer.weights);
            readBias(layer.bias);
        };
        readLayer(model->first);
        readLayer(model->second);
        readLayer(model->projection);
        readBias(model->flags);
        readBias(model->promotions);
        return model;
    }();
    head = weights.get();
}
