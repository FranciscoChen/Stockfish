// SPDX-License-Identifier: GPL-3.0-or-later
// Read Python's FEN, raw move and expected logit fixtures. Consecutive
// positions reuse the same scorer to exercise incremental updates and caches.
#include "policy_v6.h"
#include <cmath>
#include <iostream>
#include <sstream>

int main(int argc, char** argv) {
    using namespace Stockfish;
    PolicyV6 policy;
    if (argc != 2 || !policy.begin_search(argv[1]) || !policy.available())
        return 1;
    std::string fen, line;
    int tested = 0;
    while (std::getline(std::cin, fen) && std::getline(std::cin, line)) {
        Position pos;
        if (auto error = pos.set(fen, false)) {
            std::cerr << fen << " " << error->what() << '\n';
            return 1;
        }
        std::istringstream moves(line);
        int raw;
        float expected;
        while (moves >> raw >> expected) {
            ExtMove pair[2];
            pair[0] = Move(u16(raw));
            pair[1] = Move(u16(raw));
            float actual[2];
            if (!policy.score(pos, pair, 2, actual, 100000000)
                || std::abs(actual[0] - expected) > 0.00001f) {
                std::cerr << fen << " move " << raw << " expected " << expected
                          << " actual " << actual[0] << '\n';
                return 1;
            }
            ++tested;
        }
    }
    std::cout << tested << " matching logits\n";
    return tested ? 0 : 1;
}
