// SPDX-License-Identifier: GPL-3.0-or-later
// Fits wdl_head.h to records with a search's win/draw/loss: wdl_head_fit NET HELD OUT RECORDS...
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <vector>
#include "evaluate.h"
#include "leaf.h"
#include "nnue/nnue_accumulator.h"
#include "position.h"
#include "train_stream.h"
#include "wdl_head.h"
using namespace Stockfish;
constexpr int N = WdlHead::Inputs, L = WdlHead::Last, S = Eval::NNUE::RawLayerStacks, T = 6;
struct Row { u8 x[L]; i16 v; u8 rule, stack; u16 w, l; float fw, fl; };  // fw, fl: the old formula's answer
static std::unique_ptr<Eval::NNUE::Network> net;
template<class F> void parallel(F f) { std::vector<std::thread> t; for (int k = 0; k < T; ++k) t.emplace_back([=] { f(k); }); for (auto& x : t) x.join(); }
static Train::Pos place(const Net::Record& r) { Train::Pos p{}; p.occ = r.occ; std::memcpy(p.nib, r.nib, 16); p.stmRule50 = r.stmRule50; p.ep = 64; return p; }
static std::vector<Row> read(const char* path, int every) {
    std::vector<Net::Record> r; { FILE* f = std::fopen(path, "rb"); if (!f) std::exit(1); std::vector<Net::Record> b(1 << 16); size_t n, i = 0; while ((n = std::fread(b.data(), 32, b.size(), f))) for (size_t k = 0; k < n; ++k, ++i) if (i % every == 0) r.push_back(b[k]); std::fclose(f); }
    std::vector<std::vector<Row>> out(T);
    parallel([&](int k) {
        auto acc = std::make_unique<Eval::NNUE::AccumulatorStack>(); auto cache = std::make_unique<Eval::NNUE::AccumulatorCaches>(*net); auto pos = std::make_unique<Position>(); Eval::NNUE::Network::Last last;
        for (size_t i = r.size() * k / T; i < r.size() * (k + 1) / T; ++i) {
            if (pos->set(Train::fen(place(r[i])), true) || pos->checkers()) continue;
            acc->reset(); Row y; const Value v = net->evaluate(*pos, *acc, *cache, last); std::memcpy(y.x, last.x, L); y.v = i16(std::clamp<int>(v, -30000, 30000)); y.rule = u8(pos->rule50_count()); y.stack = u8(last.stack); y.w = r[i].w; y.l = r[i].l;
            const WDL o = to_wdl(Eval::evaluate(*net, *pos, *acc, *cache), *pos); y.fw = o.w; y.fl = o.l; out[k].push_back(y);
        } });
    std::vector<Row> all; for (auto& o : out) { all.insert(all.end(), o.begin(), o.end()); std::vector<Row>().swap(o); } return all;
}
static void input(const Row& r, float* x) { for (int i = 0; i < L; ++i) x[i] = r.x[i]; WdlHead::extra(x + L, Value(r.v), r.rule); }
static void soft(const float* z, float* p) { const float m = std::max({z[0], z[1], 0.f}), a = std::exp(z[0] - m), b = std::exp(z[1] - m), c = std::exp(-m), t = a + b + c; p[0] = a / t, p[1] = b / t, p[2] = c / t; }
static double kl(const Row& r, const float* p) { const double t[3] = {r.w / 65536., r.l / 65536., std::max(0., 1 - (r.w + r.l) / 65536.)}; double s = 0; for (int i = 0; i < 3; ++i) if (t[i] > 0) s += t[i] * std::log(t[i] / std::max(1e-6, double(p[i]))); return s; }
static void score(const char* name, const std::vector<Row>& R, const WdlHead* h) {
    std::vector<double> a(T), q(T); parallel([&](int k) { float x[N], p[3], z[2]; for (size_t i = R.size() * k / T; i < R.size() * (k + 1) / T; ++i) { const auto& r = R[i];
        if (h) { input(r, x); for (int o : {0, 1}) { z[o] = 0; for (int j = 0; j < N; ++j) z[o] += h->weight[r.stack][o][j] * x[j]; } soft(z, p); } else p[0] = r.fw, p[1] = r.fl, p[2] = 1 - r.fw - r.fl;
        a[k] += kl(r, p); const double d = p[0] - p[1] - (double(r.w) - r.l) / 65536; q[k] += d * d; } });
    for (int k = 1; k < T; ++k) a[0] += a[k], q[0] += q[k]; std::printf("%-34s KL %.5f, squared error of win - loss %.6f, %zu positions\n", name, a[0] / R.size(), q[0] / R.size(), R.size()); std::fflush(stdout);
}
// Adam on one stack's rows (convex); numbers below L only when full. pull: towards the start.
static void fit(std::vector<const Row*>& R, float (&w)[2][N], bool full, int epochs, float lr, float pull, unsigned seed) {
    float start[2][N]; std::memcpy(start, w, sizeof w); double m[2][N]{}, s[2][N]{}; std::mt19937 rng(seed); const size_t B = 1024; const long steps = std::max<long>(300, epochs * long(R.size() / B + 1)); double b1 = 1, b2 = 1; size_t at = R.size();
    float scale[N]; for (int j = 0; j < N; ++j) scale[j] = j < L ? 1.f / 64 : 1.f;
    std::vector<std::array<double, 2>> dummy;
    for (long t = 0; t < steps; ++t) {
        double g[2][N]{}; float x[N], z[2], p[3]; size_t n = std::min(B, R.size());
        for (size_t i = 0; i < n; ++i) { if (at >= R.size()) std::shuffle(R.begin(), R.end(), rng), at = 0; const Row& r = *R[at++]; input(r, x);
            for (int o : {0, 1}) { float u = 0; for (int j = full ? 0 : L; j < N; ++j) u += w[o][j] * x[j]; z[o] = u; } soft(z, p); const float d[2] = {p[0] - r.w / 65536.f, p[1] - r.l / 65536.f};
            for (int o : {0, 1}) for (int j = full ? 0 : L; j < N; ++j) g[o][j] += d[o] * x[j]; }
        b1 *= .9, b2 *= .999; const double rate = lr * .5 * (1 + std::cos(3.14159265 * t / steps)) + lr * .01;
        for (int o : {0, 1}) for (int j = full ? 0 : L; j < N; ++j) { const double u = g[o][j] / n * scale[j] + pull / R.size() * (w[o][j] - start[o][j]) / scale[j]; m[o][j] = .9 * m[o][j] + .1 * u; s[o][j] = .999 * s[o][j] + .001 * u * u; w[o][j] -= float(rate * scale[j] * (m[o][j] / (1 - b1)) / (std::sqrt(s[o][j] / (1 - b2)) + 1e-9)); }
    }
}
int main(int c, char** v) {
    if (c < 5) return 1; net = std::make_unique<Eval::NNUE::Network>(); Eval::NNUE::EvalFile file; net->load("", v[1], file);
    const auto held = read(v[2], 1); score("fixed formula (test 12)", held, nullptr);
    std::vector<Row> R; for (int i = 4; i < c; ++i) { auto a = read(v[i], 1); R.insert(R.end(), a.begin(), a.end()); std::printf("%s: %zu in all\n", v[i], R.size()); std::fflush(stdout); }
    std::vector<std::vector<const Row*>> by(S); for (auto& r : R) by[r.stack].push_back(&r);
    auto h = std::make_unique<WdlHead>(); std::memset((void*) h.get(), 0, sizeof *h);
    { std::vector<const Row*> some; for (size_t i = 0; i < R.size(); i += R.size() / 1000000 + 1) some.push_back(&R[i]); float w[2][N]{}; w[0][L] = 1, w[1][L] = -1; fit(some, w, false, 4, .03f, 0, 1); for (int s = 0; s < S; ++s) std::memcpy(h->weight[s], w, sizeof w); }
    score("one conversion for all", held, h.get());
    std::vector<int> order; for (int s = 0; s < S; ++s) if (!by[s].empty()) order.push_back(s); std::sort(order.begin(), order.end(), [&](int a, int b) { return by[a].size() > by[b].size(); });
    std::printf("%zu stacks seen, largest %zu, median %zu, smallest %zu\n", order.size(), by[order[0]].size(), by[order[order.size() / 2]].size(), by[order.back()].size());
    for (bool full : {false, true}) { std::atomic<size_t> next{0}; parallel([&](int) { for (size_t i; (i = next++) < order.size();) fit(by[order[i]], h->weight[order[i]], full, full ? 6 : 3, full ? .02f : .01f, 3, 7 + order[i]); }); score(full ? "last layer, a head a stack" : "value only, a conversion a stack", held, h.get()); }
    FILE* f = std::fopen(v[3], "wb"); std::fwrite(h.get(), sizeof *h, 1, f); return std::fclose(f);
}
