// SPDX-License-Identifier: GPL-3.0-or-later
// The packed networks: value (1,194,272 bytes), then policy (303,456 bytes), then the shifts of training's normalization (4,544 bytes; a
// file from before ends without them). Same order for reading and writing.
#pragma once
#include "policy.h"
#include <cstdio>
#include <string>
namespace pivot {
template<class IO> bool transfer(ValueWeights& v, PolicyWeights& p, IO bytes, bool shifts = true) {
    const auto f = [&](auto& a) { return bytes(&a, sizeof a); };
    bool ok = f(v.piece) && f(v.opponent) && f(v.pair) && f(v.runner) && f(v.room) && f(v.extra) && f(v.force) && f(v.clock) && f(v.rights) && f(v.ep) && f(v.control) && f(v.line) && f(v.site) && f(v.source);
    for (auto& s : v.stage) {
        ok = ok && f(s.first.weight) && f(s.first.bias);
        for (auto& d : s.deep) ok = ok && f(d.weight) && f(d.bias);
        ok = ok && f(s.out) && f(s.bias);
    }
    return ok && f(v.role) && f(v.shift) && f(v.part) && f(p.target) && f(p.place) && f(p.weight) && f(p.bias) && f(p.context) && f(p.origin) && f(p.destination) && f(p.direction) && f(p.leave) && f(p.arrive) && f(p.ray) && f(p.event) && f(p.cover) && f(p.special) && (!shifts || (f(v.scale) && f(v.add) && f(v.lift) && f(p.start) && f(p.rest)));
}
constexpr long OldBytes = 1194272 + 303456, NetBytes = OldBytes + 4544;
inline bool load(const std::string& path, ValueWeights& v, PolicyWeights& p) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END); const long size = std::ftell(f); std::rewind(f); v.plain(), p.plain();
    const bool ok = (size == OldBytes || size == NetBytes) && transfer(v, p, [&](void* a, size_t n) { return std::fread(a, 1, n, f) == n; }, size == NetBytes);
    std::fclose(f);
    if (ok) v.expand();
    return ok;
}
// Written beside and renamed: a reader never sees half a file.
inline bool save(const std::string& path, ValueWeights& v, PolicyWeights& p) {
    FILE* f = std::fopen((path + ".new").c_str(), "wb");
    if (!f) return false;
    const bool ok = transfer(v, p, [&](void* a, size_t n) { return std::fwrite(a, 1, n, f) == n; }) && std::ftell(f) == NetBytes;
    return !std::fclose(f) && ok && !std::rename((path + ".new").c_str(), path.c_str());
}
}  // namespace pivot
