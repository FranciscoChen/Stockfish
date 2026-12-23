// SPDX-License-Identifier: GPL-3.0-or-later
#include "policy.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#ifdef CHESSIL_SELFPLAY
    #include <atomic>
    #include <mutex>
#endif
#include <vector>

#include "params.h"
#include "policy_weights.h"
#include "polyglot_random.h"

namespace Stockfish {

static_assert(sizeof(PolicyWeights) == PolicyFeatures::Size);

namespace {

struct BookEntry {
    u64 key;
    u16 move, weight;  // Polyglot move; prior x 65535
};
std::vector<BookEntry> book;  // sorted by key

u64 polyglot_key(const Position& pos) {
    u64 key = 0;
    for (Bitboard b = pos.pieces(); b;)
    {
        const Square s = pop_lsb(b);
        const Piece  p = pos.piece_on(s);
        key ^= PolyglotRandom[64 * (2 * (type_of(p) - PAWN) + (color_of(p) == WHITE)) + s];
    }
    const CastlingRights rights[] = {WHITE_OO, WHITE_OOO, BLACK_OO, BLACK_OOO};
    for (int i = 0; i < 4; ++i)
        key ^= pos.can_castle(rights[i]) ? PolyglotRandom[768 + i] : 0;
    // Polyglot counts en passant only when a pawn can take.
    const Square ep = pos.ep_square();
    if (ep != SQ_NONE && (Attacks::attacks_bb(PAWN, ep, ~pos.side_to_move()) & pos.pieces(pos.side_to_move(), PAWN)))
        key ^= PolyglotRandom[772 + file_of(ep)];
    return pos.side_to_move() == WHITE ? key ^ PolyglotRandom[780] : key;
}

// Polyglot moves: to, from (6 bits each), promotion 1-4 = N..Q; castling is
// king takes rook, as in Stockfish.
u16 polyglot_move(Move m) {
    const int promotion = m.type_of() == PROMOTION ? m.promotion_type() - KNIGHT + 1 : 0;
    return u16(promotion << 12 | int(m.from_sq()) << 6 | int(m.to_sq()));
}

// The book's distribution over the legal moves (sharpened like the table's by
// PolicyTemp), zero for moves it lacks. Returns how many legal moves it holds.
int book_priors(const Position& pos, const Move* moves, int n, float* out) {
    if (book.empty() || pos.game_ply() > param(PolicyBookPlies))
        return 0;
    const u64 key   = polyglot_key(pos);
    auto      entry = std::lower_bound(book.begin(), book.end(), key,
                                       [](const BookEntry& e, u64 k) { return e.key < k; });
    // Each legal move by its Polyglot code, so an entry finds its move in one
    // step. The slots are never cleared: a stale one fails the check below.
    thread_local u8 slot[1 << 15];
    for (int i = 0; i < n; ++i)
        slot[polyglot_move(moves[i])] = u8(i), out[i] = 0;
    const float power = 1.0f / paramf(PolicyTemp, 100);
    float       total = 0;
    int         held  = 0;
    for (; entry != book.end() && entry->key == key; ++entry)
    {
        const int i = slot[entry->move & 0x7FFF];
        if (i < n && polyglot_move(moves[i]) == entry->move)
        {
            const float w = entry->weight / 65535.0f;
            total += out[i] = power == 1 ? w : std::pow(w, power);
            ++held;
        }
    }
    if (total <= 0)
        return 0;
    for (int i = 0; i < n; ++i)
        out[i] *= 1 / total;
    return held;
}

}  // namespace

bool load_policy_book(const std::string& path) {
    book.clear();
    if (path.empty())
        return true;
    std::ifstream file(path, std::ios::binary);
    unsigned char r[16];
    while (file.read(reinterpret_cast<char*>(r), 16))  // big-endian >QHHI
    {
        u64 key = 0;
        for (int i = 0; i < 8; ++i)
            key = key << 8 | r[i];
        book.push_back({key, u16(r[8] << 8 | r[9]), u16(r[10] << 8 | r[11])});
    }
    book.shrink_to_fit();
    return !book.empty() && std::is_sorted(book.begin(), book.end(), [](auto& a, auto& b) { return a.key < b.key; });
}

// A book holding every legal move is a policy (the BT4 book) and is used as
// is; one holding some, like most Polyglot books, is blended with the table
// so the moves it leaves out keep their table priors.
#ifdef CHESSIL_SELFPLAY
// Training mode: the table can be replaced while selfplay threads read it.
// Two buffers: a load fills the one not in use, then switches. (A reader
// slower than two loads, minutes apart, would see a mix: harmless.)
namespace {
alignas(64) i8          Tables[2][sizeof(PolicyWeights)];
std::atomic<const i8*>  Current{PolicyWeights};
std::mutex              LoadMutex;
int                     NextTable = 0;
}  // namespace

bool load_policy_table(const std::string& path) {
    std::lock_guard<std::mutex> hold(LoadMutex);
    std::ifstream file(path, std::ios::binary);
    i8*           next = Tables[NextTable];
    if (!file.read(reinterpret_cast<char*>(next), sizeof(PolicyWeights)) || file.peek() != EOF)
        return false;
    Current.store(next, std::memory_order_release);
    NextTable ^= 1;
    return true;
}

void policy_priors(const Position& pos, const Move* moves, int n, float* out, int temp) {
    const i8* Weights = Current.load(std::memory_order_acquire);
#else
    #define Weights PolicyWeights
void policy_priors(const Position& pos, const Move* moves, int n, float* out) {
#endif
    float     fromBook[MAX_MOVES];
    const int held = book_priors(pos, moves, n, fromBook);
    if (held == n)
    {
        std::copy(fromBook, fromBook + n, out);
        return;
    }
    const PolicyFeatures features(pos);
#ifdef CHESSIL_SELFPLAY
    const float          scale = 1.0f / (32 * (temp > 0 ? temp / 100.0f : paramf(PolicyTemp, 100)));
#else
    const float          scale = 1.0f / (32 * paramf(PolicyTemp, 100));
#endif
    float                best  = -1e9f;

    for (int i = 0; i < n; ++i)
    {
        int sum = 0;
        for (int index : features(moves[i]))
            sum += Weights[index];
        best = std::max(best, out[i] = sum * scale);
    }

    float total = 0;
    for (int i = 0; i < n; ++i)
        total += out[i] = std::exp(out[i] - best);
    for (int i = 0; i < n; ++i)
        out[i] /= total;
    if (held)
        for (int i = 0, mix = param(PolicyBookMix); i < n; ++i)
            out[i] = (100 - mix) / 100.0f * out[i] + mix / 100.0f * fromBook[i];
}

}  // namespace Stockfish
