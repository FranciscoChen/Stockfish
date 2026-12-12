// SPDX-License-Identifier: GPL-3.0-or-later
#include "policy_v12.h"

#include <memory>

#if !defined(_MSC_VER) && !defined(__wasm__)
    #define INCBIN_SILENCE_BITCODE_WARNING
    #define INCBIN_PREFIX Stockfish
    #include "incbin/incbin.h"
INCBIN(Stockfish::i8, EmbeddedV12, "policy-v12-embedded.policy");
#endif

void Stockfish::PolicyV12::begin_search(u64 trunkId) {
    spent = 0;
    head  = nullptr;
#if !defined(_MSC_VER) && !defined(__wasm__)
    using Policy::Head;
    const auto* data = reinterpret_cast<const u8*>(INCBIN_CONCATENATE(Stockfish, EmbeddedV12Data));
    if (INCBIN_CONCATENATE(Stockfish, EmbeddedV12Size) != 16 + sizeof(Head)
        || std::memcmp(data, Head::Magic, 8))
        return;

    u64 expected = 0;
    for (int i = 0; i < 8; ++i)
        expected |= u64(data[8 + i]) << (8 * i);
    if (expected != trunkId)
        return;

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
#else
    (void) trunkId;
#endif
}
