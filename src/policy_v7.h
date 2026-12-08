/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef POLICY_V7_H_INCLUDED
#define POLICY_V7_H_INCLUDED

#include <array>
#include <iosfwd>
#include <string>
#include <vector>

#include "types.h"

namespace Stockfish {

class Position;
struct ExtMove;

// Per-worker quiet-move policy. The value network supplies its input activations.
class PolicyV7 {
   public:
    static constexpr int ShortlistSize = 8;

    bool begin_search(const std::string& filename, u64 trunkId);
    void clear_cache();
    bool score(const Position&, const ExtMove*, int count, float* logits, u64 nodes);

    bool available() const { return !net.output.empty(); }

    bool can_order(Key key) const {
        const auto& slot = evalCache[key % evalCache.size()];
        const auto& rows = rowCache[key % rowCache.size()];
        return (slot.valid && slot.key == key) || (rows.count && rows.key == key);
    }

    u8* capture_eval(Key key) {
        auto& slot = evalCache[key % evalCache.size()];
        slot.key   = key;
        slot.valid = true;
        return slot.values.data();
    }

   private:
    static constexpr int Features = 128;

    struct Net {
        u64              trunkId = 0;
        std::vector<i8>  output;
        std::vector<i16> offsets;
    };
    struct CachedRows {
        Key                              key   = 0;
        int                              count = 0;
        std::array<Move, ShortlistSize>  moves;
        std::array<float, ShortlistSize> logits;
    };
    struct EvalFeatures {
        Key                      key   = 0;
        bool                     valid = false;
        std::array<u8, Features> values;
    };
    std::array<CachedRows, 512>   rowCache{};
    std::array<EvalFeatures, 256> evalCache{};
    Net                           net;
    std::string                   path;
    u64                           spent = 0;

    static bool load(std::istream&, u64 trunkId, Net&);
};

}  // namespace Stockfish

#endif  // #ifndef POLICY_V7_H_INCLUDED
