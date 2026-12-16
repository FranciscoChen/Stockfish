// SPDX-License-Identifier: GPL-3.0-or-later
// Trains chessil's policy table (src/policy.h) on BT4 prior labels.
// Adapted from the quiet-l5 trainer: same input lines, Adagrad step, snapshot
// averaging and int8 quantization (32 units per logit), but every legal move
// is scored, with features from the engine's own PolicyFeatures.
//
// usage: policy_train [OPTIMIZER] < lines
//   lines: "T <json>" to train, "V <json>" to validate, where <json> holds
//   "fen", "moves" (UCI) and "probabilities" (BT4 prior over all legal moves).
// Writes table.bin and optimizer in the working directory; prints metrics.
// "qCE" is cross-entropy over quiet moves only, as the L5 trainer measures it.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "../src/movegen.h"
#include "../src/policy.h"
#include "../src/position.h"
#include "../src/uci.h"

using namespace Stockfish;

namespace {

constexpr int Size = PolicyFeatures::Size;
double        w[Size], acc[Size], sumw[Size], g[Size];
signed char   q[Size];

struct Item {
    std::array<int, PolicyFeatures::Lookups> idx;
    double                                   p, z;
    bool                                     quiet;
};

std::string uci(Move m) {
    Square from = m.from_sq(), to = m.to_sq();
    if (m.type_of() == CASTLING)
        to = make_square(to > from ? FILE_G : FILE_C, rank_of(from));
    std::string s = UCIEngine::square(from) + UCIEngine::square(to);
    if (m.type_of() == PROMOTION)
        s += " pnbrqk"[m.promotion_type()];
    return s;
}

// Returns the JSON string array or number array that follows key.
const char* after(const std::string& s, const char* key) {
    const char* p = strstr(s.c_str(), key);
    return p ? p + strlen(key) : nullptr;
}

}  // namespace

// position.cpp prints squares through UCIEngine; uci.cpp is not linked here.
std::string UCIEngine::square(Square s) { return std::string{char('a' + file_of(s)), char('1' + rank_of(s))}; }

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    long ntrain = 0, nval = 0, moves = 0, nsnap = 0, skip = 0, top1 = 0, top3 = 0, nq = 0;
    double ce = 0, uniform = 0, qce = 0;
    if (argc == 2)
    {
        std::ifstream f(argv[1], std::ios::binary);
        auto          read = [&](auto& x) { f.read(reinterpret_cast<char*>(&x), sizeof(x)); };
        read(ntrain), read(moves), read(nsnap), read(w), read(acc), read(sumw);
        if (!f || f.peek() != EOF || ntrain / 4096 != nsnap)
            return 9;
    }

    auto        pos = std::make_unique<Position>();
    std::string line;
    Item        a[MAX_MOVES];
    while (std::getline(std::cin, line))
    {
        const bool  train = line[0] == 'T';
        const char* fen   = after(line, "\"fen\": \"");
        const char* m     = after(line, "\"moves\": [");
        const char* p     = after(line, "\"probabilities\": [");
        if (!fen || !m || !p)
            return 2;
        if (pos->set(std::string(fen, strchr(fen, '"')), false))
            return 3;

        const MoveList<ALL> legal(*pos);
        const PolicyFeatures features(*pos);
        int                  n = 0;
        double               total = 0;
        while (*m == '"')
        {
            const char* end = strchr(m + 1, '"');
            char*       r;
            const double prob = strtod(p, &r);
            if (!end || r == p || !(prob >= 0))
                return 4;
            const std::string text(m + 1, end);
            const Move* mv = std::find_if(legal.begin(), legal.end(), [&](Move x) { return uci(x) == text; });
            if (mv == legal.end())
                return 5;
            a[n++] = {features(*mv), prob, 0,
                      mv->type_of() == NORMAL && pos->empty(mv->to_sq())};
            total += prob;
            m = end + 1, p = r;
            if (*m == ',')
                m += 2;
            if (*p == ',')
                p += 2;
        }
        if (*m != ']' || *p != ']')
            return 6;
        if (n < 2 || total < 0.05)
        {
            ++skip;
            continue;
        }
        if (!train && !nval)  // validate the averaged, quantized table
            for (int i = 0; i < Size; ++i)
                q[i] = std::clamp(std::lround(32 * (sumw[i] + (w[i] - sumw[i]) * ((ntrain % 4096) / 131072.))), -127L, 127L);

        double norm = 0;
        int    best = 0;
        for (int i = 0; i < n; ++i)
        {
            double z = 0;
            for (int x : a[i].idx)
                z += train ? w[x] : q[x] / 32.;
            norm += a[i].z = std::exp(z);
            a[i].p /= total;
            if (a[i].p > a[best].p)
                best = i;
        }

        if (train)
        {
            for (int i = 0; i < n; ++i)
                for (int x : a[i].idx)
                    g[x] += a[i].p - a[i].z / norm;
            for (int i = 0; i < n; ++i)
                for (int x : a[i].idx)
                    if (g[x])
                    {
                        acc[x] += g[x] * g[x];
                        w[x] += .004 * g[x] / std::sqrt(.25 + acc[x]);
                        g[x] = 0;
                    }
            moves += n;
            if (++ntrain % 4096 == 0)
            {
                ++nsnap;
                for (int i = 0; i < Size; ++i)
                    sumw[i] += (w[i] - sumw[i]) / std::min(nsnap, 32L);
                if (nsnap % 16 == 0)
                    std::cerr << "trained " << ntrain << "\n";
            }
            continue;
        }

        int rank = 1;
        for (int i = 0; i < n; ++i)
        {
            rank += a[i].z > a[best].z || (a[i].z == a[best].z && i < best);
            ce -= a[i].p * std::log(a[i].z / norm);
        }
        uniform += std::log(n);
        ++nval, top1 += rank == 1, top3 += rank <= 3;

        // Quiet moves alone, renormalized, as the L5 trainer scores them.
        double qp = 0, qz = 0;
        int    quiet = 0;
        for (int i = 0; i < n; ++i)
            if (a[i].quiet)
                qp += a[i].p, qz += a[i].z, ++quiet;
        if (quiet >= 2 && qp >= 0.05)
        {
            for (int i = 0; i < n; ++i)
                if (a[i].quiet)
                    qce -= a[i].p / qp * std::log(a[i].z / qz);
            ++nq;
        }
    }
    if (!nval)
        return 8;
    std::cerr << "train " << ntrain << " moves " << moves << " skipped " << skip << " validation " << nval
              << " top1 " << double(top1) / nval << " top3 " << double(top3) / nval << " CE " << ce / nval
              << " uniform " << uniform / nval << " qvalidation " << nq << " qCE " << qce / std::max(nq, 1L)
              << "\n";

    // q is the table that was validated.
    std::ofstream out("table.bin", std::ios::binary);
    out.write(reinterpret_cast<char*>(q), Size);
    std::ofstream f("optimizer", std::ios::binary);
    auto          write = [&](auto& x) { f.write(reinterpret_cast<char*>(&x), sizeof(x)); };
    write(ntrain), write(moves), write(nsnap), write(w), write(acc), write(sumw);
    return out && f ? 0 : 10;
}
