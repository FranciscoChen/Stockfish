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

#include "tbprobe.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string_view>
#include <filesystem>
#include <sys/stat.h>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../attacks.h"
#include "../bitboard.h"
#include "../misc.h"
#include "../movegen.h"
#include "../position.h"
#include "../rootmove.h"
#include "../types.h"
#include "../zobrist.h"

#ifndef _WIN32
    #include <fcntl.h>
    #include <sys/mman.h>
    #include <unistd.h>
#else
    #define WIN32_LEAN_AND_MEAN
    #ifndef NOMINMAX
        #define NOMINMAX  // Disable macros min() and max()
    #endif
    #include <windows.h>
#endif

#ifdef NO_TABLEBASES

// Stubbed out impls
namespace Stockfish::Tablebases {

int MaxCardinality;

void init(const std::string&) {}

WDLScore probe_wdl(Position&, ProbeState* result) {
    *result = FAIL;
    return WDLDraw;
}

WDLScore probe_wdl(Position& pos, ProbeState* result, const Move*, int) {
    return probe_wdl(pos, result);
}

int probe_dtz(Position&, ProbeState* result) {
    *result = FAIL;
    return 0;
}

bool root_probe(Position&, Search::RootMoves&, bool, bool, const std::function<bool()>&) {
    return false;
}

bool root_probe_wdl(Position&, Search::RootMoves&, bool) { return false; }

Config rank_root_moves(
  const Options&, Position&, Search::RootMoves&, bool, const std::function<bool()>&) {
    return Config{};
}

}  // namespace Stockfish::Tablebases

#else

using namespace Stockfish::Tablebases;

int Stockfish::Tablebases::MaxCardinality;

namespace Stockfish {

namespace {

constexpr int TBPIECES = 7;  // Max number of supported pieces
constexpr int MAX_DTZ =
  1 << 18;  // Max DTZ supported times 2, large enough to deal with the syzygy TB limit.

enum {
    BigEndian,
    LittleEndian
};
enum TBType {
    WDL,
    DTZ
};  // Used as template parameter

// Each table has a set of flags: all of them refer to DTZ tables, the last one to WDL tables
enum TBFlag {
    STM         = 1,
    Mapped      = 2,
    WinPlies    = 4,
    LossPlies   = 8,
    Wide        = 16,
    SingleValue = 128
};

inline WDLScore operator-(WDLScore d) { return WDLScore(-int(d)); }
inline Square   operator^(Square s, int i) { return Square(int(s) ^ i); }

constexpr std::string_view PieceToChar = " PNBRQK  pnbrqk";

int MapPawns[SQUARE_NB];
int MapB1H1H7[SQUARE_NB];
int MapA1D1D4[SQUARE_NB];
int MapKK[10][SQUARE_NB];  // [MapA1D1D4][SQUARE_NB]

int Binomial[6][SQUARE_NB];     // [k][n] k elements from a set of n elements
int LeadPawnIdx[6][SQUARE_NB];  // [leadPawnsCnt][SQUARE_NB]
int LeadPawnsSize[6][4];        // [leadPawnsCnt][FILE_A..FILE_D]

// Comparison function to sort leading pawns in ascending MapPawns[] order
bool pawns_comp(Square i, Square j) { return MapPawns[i] < MapPawns[j]; }
int  off_A1H8(Square sq) { return int(rank_of(sq)) - file_of(sq); }

constexpr Value WDL_to_value[] = {-VALUE_TB, VALUE_DRAW - 2, VALUE_DRAW, VALUE_DRAW + 2, VALUE_TB};

template<typename T, int Half = sizeof(T) / 2, int End = sizeof(T) - 1>
inline void swap_endian(T& x) {
    static_assert(std::is_unsigned_v<T>, "Argument of swap_endian not unsigned");

    u8 tmp, *c = (u8*) &x;
    for (int i = 0; i < Half; ++i)
        tmp = c[i], c[i] = c[End - i], c[End - i] = tmp;
}
template<>
inline void swap_endian<u8>(u8&) {}

template<typename T, int LE>
T number(void* addr) {
    T v;

    if (uintptr_t(addr) & (alignof(T) - 1))  // Unaligned pointer (very rare)
        std::memcpy(&v, addr, sizeof(T));
    else
        v = *((T*) addr);

    if (LE != IsLittleEndian)
        swap_endian(v);
    return v;
}

// DTZ tables don't store valid scores for moves that reset the rule50 counter
// like captures and pawn moves but we can easily recover the correct dtz of the
// previous move if we know the position's WDL score.
int dtz_before_zeroing(WDLScore wdl) {
    return wdl == WDLWin         ? 1
         : wdl == WDLCursedWin   ? 101
         : wdl == WDLBlessedLoss ? -101
         : wdl == WDLLoss        ? -1
                                 : 0;
}

// Return the sign of a number (-1, 0, 1)
template<typename T>
int sign_of(T val) {
    return (T(0) < val) - (val < T(0));
}

// Numbers in little-endian used by sparseIndex[] to point into blockLength[]
struct SparseEntry {
    char block[4];   // Number of block
    char offset[2];  // Offset within the block
};

static_assert(sizeof(SparseEntry) == 6, "SparseEntry must be 6 bytes");

using Sym = u16;  // Huffman symbol

struct LR {
    enum Side {
        Left,
        Right
    };

    u8 lr[3];  // The first 12 bits is the left-hand symbol, the second 12
               // bits is the right-hand symbol. If the symbol has length 1,
               // then the left-hand symbol is the stored value.
    template<Side S>
    Sym get() {
        return S == Left  ? ((lr[1] & 0xF) << 8) | lr[0]
             : S == Right ? (lr[2] << 4) | (lr[1] >> 4)
                          : (assert(false), Sym(-1));
    }
};

static_assert(sizeof(LR) == 3, "LR tree entry must be 3 bytes");

constexpr usize SymCount   = 4096;
constexpr int   PrefixBits = 9;
constexpr u64   HashFactor = 11400714819323198485ULL;
static_assert(PrefixBits * 256 < 4096);

bool fits(const u8* p, u64 count, u64 stride, const u8* end) {

    if (p > end)
        return false;

    const u64 room = u64(end - p);
    return count == 0 || stride <= room / count;
}

// Tablebases data layout is structured as following:
//
//  TBFile:   memory maps/unmaps the physical .rtbw and .rtbz files
//  TBTable:  one object for each file with corresponding indexing information
//  TBTables: has ownership of TBTable objects, keeping a list and a hash

// class TBFile memory maps/unmaps the single .rtbw and .rtbz files. Files are
// memory mapped for best performance. Files are mapped at first access: at init
// time only existence of the file is checked.
class TBFile: public std::ifstream {

    std::filesystem::path fname;

   public:
    // Look for and open the file among the Paths directories where the .rtbw
    // and .rtbz files can be found. Multiple directories are separated by ";"
    // on Windows and by ":" on Unix-based operating systems.
    //
    // Example:
    // C:\tb\wdl345;C:\tb\wdl6;D:\tb\dtz345;D:\tb\dtz6
    static std::vector<std::filesystem::path> Paths;

    TBFile(const std::string& f) {

        for (const auto& path : Paths)
        {
            fname = path / std::filesystem::path(f);
            std::ifstream::open(fname);
            if (is_open())
                return;
        }
    }

    u8* map(void** baseAddress, u64* mapping, usize* size, TBType type) {
        if (is_open())
            close();  // Need to re-open to get native file descriptor

    #ifndef _WIN32
        struct stat statbuf;
        int         fd = ::open(fname.c_str(), O_RDONLY | O_CLOEXEC);

        if (fd == -1)
            return *baseAddress = nullptr, nullptr;

        if (fstat(fd, &statbuf) != 0)
        {
            ::close(fd);
            return *baseAddress = nullptr, nullptr;
        }

        if (statbuf.st_size % 64 != 16)
        {
            std::cerr << "Corrupt tablebase file " << fname.string() << std::endl;
            exit(EXIT_FAILURE);
        }

        *mapping     = statbuf.st_size;
        *size        = usize(statbuf.st_size);
        *baseAddress = mmap(nullptr, statbuf.st_size, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);

        if (*baseAddress == MAP_FAILED)
        {
            std::cerr << "Could not mmap() " << fname.string() << std::endl;
            exit(EXIT_FAILURE);
        }

        #if defined(MADV_RANDOM)
        madvise(*baseAddress, statbuf.st_size, MADV_RANDOM);
        #endif
    #else
        // Note FILE_FLAG_RANDOM_ACCESS is only a hint to Windows and as such may get ignored.
        HANDLE fd = CreateFileW(fname.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);

        if (fd == INVALID_HANDLE_VALUE)
            return *baseAddress = nullptr, nullptr;

        DWORD size_high;
        DWORD size_low = GetFileSize(fd, &size_high);

        if (size_low % 64 != 16)
        {
            std::cerr << "Corrupt tablebase file " << fname.string() << std::endl;
            exit(EXIT_FAILURE);
        }

        HANDLE mmap = CreateFileMapping(fd, nullptr, PAGE_READONLY, size_high, size_low, nullptr);
        CloseHandle(fd);

        if (!mmap)
        {
            std::cerr << "CreateFileMapping() failed" << std::endl;
            exit(EXIT_FAILURE);
        }

        *mapping     = u64(mmap);
        *size        = usize((u64(size_high) << 32) | size_low);
        *baseAddress = MapViewOfFile(mmap, FILE_MAP_READ, 0, 0, 0);

        if (!*baseAddress)
        {
            std::cerr << "MapViewOfFile() failed, name = " << fname.string()
                      << ", error = " << GetLastError() << std::endl;
            exit(EXIT_FAILURE);
        }
    #endif
        u8* data = (u8*) *baseAddress;

        constexpr u8 Magics[][4] = {{0xD7, 0x66, 0x0C, 0xA5}, {0x71, 0xE8, 0x23, 0x5D}};

        if (memcmp(data, Magics[type == WDL], 4))
        {
            std::cerr << "Corrupted table in file " << fname.string() << std::endl;
            exit(EXIT_FAILURE);
        }

        return data + 4;  // Skip Magics's header
    }

    static void unmap(void* baseAddress, u64 mapping) {

    #ifndef _WIN32
        munmap(baseAddress, mapping);
    #else
        UnmapViewOfFile(baseAddress);
        CloseHandle((HANDLE) mapping);
    #endif
    }
};

std::vector<std::filesystem::path> TBFile::Paths;

// struct PairsData contains low-level indexing information to access TB data.
// There are 8, 4, or 2 PairsData records for each TBTable, according to the type
// of table and if positions have pawns or not. It is populated at first access.
struct PairsData {
    u8    flags;               // Table flags, see enum TBFlag
    u8    maxSymLen;           // Maximum length in bits of the Huffman symbols
    u8    minSymLen;           // Minimum length in bits of the Huffman symbols
    u32   blocksNum;           // Number of blocks in the TB file
    usize sizeofBlock;         // Block size in bytes
    usize span;                // About every span values there is a SparseIndex[] entry
    Sym*  lowestSym;           // lowestSym[l] is the symbol of length l with the lowest value
    u16*  blockLength;         // Number of stored positions (minus one) for each block: 1..65536
    u32   blockLengthSize;     // Size of blockLength[] table: padded so it's bigger than blocksNum
    SparseEntry* sparseIndex;  // Partial indices into blockLength[]
    usize        sparseIndexSize;  // Size of SparseIndex[] table
    u8*          data;             // Start of Huffman compressed data
    u8*          dataEnd;
    std::vector<u64>
      base64;  // base64[l - min_sym_len] is the 64bit-padded lowest symbol of length l
    std::vector<u8> symlen;  // Number of values (-1) represented by a given Huffman symbol: 1..256
    Piece           pieces[TBPIECES];  // Position pieces: the order of pieces defines the groups
    u64 groupIdx[TBPIECES + 1];        // Start index used for the encoding of the group's pieces
    int groupLen[TBPIECES + 1];        // Number of pieces in a given group: KRKN -> (3, 1)
    u16 map_idx[4];  // WDLWin, WDLLoss, WDLCursedWin, WDLBlessedLoss (used in DTZ)
    std::vector<LR>  btree;  // Expanded pairs, with constant subtrees folded into leaves
    std::vector<u16> skip;

    Sym decode(u64 bits, int& len, int i = 0) const {
        while (bits < base64[i])
            ++i;
        len = i + minSymLen;
        // Codes of a given length are consecutive, beginning at base64[i].
        const Sym sym = Sym(((bits - base64[i]) >> (64 - len))
                            + number<Sym, LittleEndian>(&lowestSym[i])) & (SymCount - 1);
        return sym < btree.size() ? sym : Sym(btree.size() - 1);
    }
};

// struct TBTable contains indexing information to access the corresponding TBFile.
// There are 2 types of TBTable, corresponding to a WDL or a DTZ file. TBTable
// is populated at init time but the nested PairsData records are populated at
// first access, when the corresponding file is memory mapped.
template<TBType Type>
struct TBTable {
    using Ret = std::conditional_t<Type == WDL, WDLScore, int>;

    static constexpr int Sides = Type == WDL ? 2 : 1;

    std::atomic_bool ready;
    void*            baseAddress;
    u8*              map;
    u64              mapping;
    Key              key;
    Key              key2;
    int              pieceCount;
    bool             hasPawns;
    bool             hasUniquePieces;
    u8               pawnCount[2];     // [Lead color / other color]
    PairsData        items[Sides][4];  // [wtm / btm][FILE_A..FILE_D or 0]

    PairsData* get(int stm, int f) { return &items[stm % Sides][hasPawns ? f : 0]; }

    TBTable() :
        ready(false),
        baseAddress(nullptr) {}
    explicit TBTable(std::initializer_list<PieceType> pieces);
    explicit TBTable(const TBTable<WDL>& wdl);

    ~TBTable() {
        if (baseAddress)
            TBFile::unmap(baseAddress, mapping);
    }
};

template<>
TBTable<WDL>::TBTable(std::initializer_list<PieceType> pieces) :
    TBTable() {

    // The second king starts Black's material. Compute both keys just as
    // Position::compute_material_key does, without constructing positions.
    int   counts[PIECE_NB]{};
    Color c = WHITE;
    key = key2 = 0;
    for (PieceType pt : pieces)
    {
        if (pt == KING && counts[W_KING])
            c = BLACK;
        const Piece pc = make_piece(c, pt);
        const int   n  = counts[pc]++;
        key  ^= Zobrist::material(pc, n);
        key2 ^= Zobrist::material(~pc, n);
    }

    pieceCount      = int(pieces.size());
    hasUniquePieces = false;
    for (PieceType pt = PAWN; pt < KING; ++pt)
        if (counts[make_piece(WHITE, pt)] == 1 || counts[make_piece(BLACK, pt)] == 1)
            hasUniquePieces = true;

    // The smaller non-empty pawn group leads.
    hasPawns     = counts[W_PAWN] || counts[B_PAWN];
    pawnCount[0] = counts[W_PAWN];
    pawnCount[1] = counts[B_PAWN];
    if (!pawnCount[0] || (pawnCount[1] && pawnCount[1] < pawnCount[0]))
        std::swap(pawnCount[0], pawnCount[1]);
}

template<>
TBTable<DTZ>::TBTable(const TBTable<WDL>& wdl) :
    TBTable() {

    // Use the corresponding WDL table to avoid recalculating all from scratch
    key             = wdl.key;
    key2            = wdl.key2;
    pieceCount      = wdl.pieceCount;
    hasPawns        = wdl.hasPawns;
    hasUniquePieces = wdl.hasUniquePieces;
    pawnCount[0]    = wdl.pawnCount[0];
    pawnCount[1]    = wdl.pawnCount[1];
}

// class TBTables creates and keeps ownership of the TBTable objects, one for
// each TB file found. It supports a fast, hash-based, table lookup. Populated
// at init time, accessed at probe time.
class TBTables {

    struct Entry {
        Key           key;
        TBTable<WDL>* wdl;
        TBTable<DTZ>* dtz;

        template<TBType Type>
        TBTable<Type>* get() const {
            return (TBTable<Type>*) (Type == WDL ? (void*) wdl : (void*) dtz);
        }
    };

    static constexpr int Size     = 1 << 12;  // 4K table, indexed by key's 12 lsb
    static constexpr int Overflow = 1;  // Number of elements allowed to map to the last bucket

    static constexpr auto MaxMaterialKeys = [] {
        constexpr int Types = COLOR_NB * (KING - PAWN);
        usize         comb  = 1;
        for (int i = 1; i <= TBPIECES - 2; ++i)
            comb = comb * (Types + TBPIECES - 2 - i + 1) / i;
        return comb - 1;
    }();
    static_assert(MaxMaterialKeys < Size, "Syzygy index must have at least one empty bucket");

    Entry hashTable[Size + Overflow];

    std::deque<TBTable<WDL>> wdlTable;
    std::deque<TBTable<DTZ>> dtzTable;
    usize                    foundDTZFiles = 0;
    usize                    foundWDLFiles = 0;

    static constexpr u32 home_bucket(Key key) { return u32(key >> 1) & (Size - 1); }

    static constexpr bool material_keys_fit() {
        u32           buckets[Size]{};
        constexpr Key Kings = Zobrist::material(W_KING, 0) ^ Zobrist::material(B_KING, 0);

        auto count_keys = [&](auto&& self, Key key, int remaining, int type, int count) -> void {
            if (remaining < TBPIECES - 2)
                ++buckets[home_bucket(key)];
            if (remaining == 0)
                return;

            constexpr int TypesPerColor = KING - PAWN;
            for (int next = type; next < COLOR_NB * TypesPerColor; ++next)
            {
                Color c        = Color(next / TypesPerColor);
                Piece piece    = make_piece(c, PieceType(PAWN + next % TypesPerColor));
                int   previous = next == type ? count : 0;
                self(self, key ^ Zobrist::material(piece, previous), remaining - 1, next,
                     previous + 1);
            }
        };
        count_keys(count_keys, Kings, TBPIECES - 2, 0, 0);

        u32 carry = 0;
        for (u32 count : buckets)
        {
            carry += count;
            if (carry != 0)
                --carry;
        }
        return carry == 0;
    }

    void insert(Key key, TBTable<WDL>* wdl, TBTable<DTZ>* dtz) {
        static_assert(material_keys_fit(), "Syzygy material keys overflow the forward scan");

        u32   homeBucket = home_bucket(key);
        Entry entry{key, wdl, dtz};

        // Ensure last element is empty to avoid overflow when looking up
        for (u32 bucket = homeBucket; bucket < Size + Overflow - 1; ++bucket)
        {
            Key otherKey = hashTable[bucket].key;
            if (otherKey == key || !hashTable[bucket].get<WDL>())
            {
                hashTable[bucket] = entry;
                return;
            }

            // Robin Hood hashing: If we've probed for longer than this element,
            // insert here and search for a new spot for the other element instead.
            u32 otherHomeBucket = home_bucket(otherKey);
            if (otherHomeBucket > homeBucket)
            {
                std::swap(entry, hashTable[bucket]);
                key        = otherKey;
                homeBucket = otherHomeBucket;
            }
        }
        std::cerr << "TB hash table size too low!" << std::endl;
        exit(EXIT_FAILURE);
    }

   public:
    template<TBType Type>
    TBTable<Type>* get(Key key) {
        for (const Entry* entry = &hashTable[home_bucket(key)];; ++entry)
        {
            if (entry->key == key || !entry->get<Type>())
                return entry->get<Type>();
        }
    }

    void clear() {
        memset(hashTable, 0, sizeof(hashTable));
        wdlTable.clear();
        dtzTable.clear();
        foundDTZFiles = 0;
        foundWDLFiles = 0;
    }

    void info() const {
        sync_cout << "info string Found " << foundWDLFiles << " WDL and " << foundDTZFiles
                  << " DTZ tablebase files (up to " << MaxCardinality << "-man)." << sync_endl;
    }

    void add(std::initializer_list<PieceType> pieces, const std::unordered_set<std::string>& names);
};

TBTables TBTables;

// If the corresponding file exists two new objects TBTable<WDL> and TBTable<DTZ>
// are created and added to the lists and hash table. Called at init time.
void TBTables::add(std::initializer_list<PieceType> pieces, const std::unordered_set<std::string>& names) {

    std::string code;

    for (PieceType pt : pieces)
        code += PieceToChar[pt];
    const auto split = code.find('K', 1);
    code.insert(split, "V");
    if (!names.empty() && !names.count(code))
        return;
    code[split] = 'v';

    TBFile file_dtz(code + ".rtbz");  // KRK -> KRvK
    if (file_dtz.is_open())
    {
        file_dtz.close();
        foundDTZFiles++;
    }

    TBFile file(code + ".rtbw");  // KRK -> KRvK

    if (!file.is_open())  // Only WDL file is checked
        return;

    file.close();
    foundWDLFiles++;

    MaxCardinality = std::max(int(pieces.size()), MaxCardinality);

    wdlTable.emplace_back(pieces);
    dtzTable.emplace_back(wdlTable.back());

    // Insert into the hash keys for both colors: KRvK with KR white and black
    insert(wdlTable.back().key, &wdlTable.back(), &dtzTable.back());
    insert(wdlTable.back().key2, &wdlTable.back(), &dtzTable.back());
}

// Save symbol boundaries while walking long blocks. Each checkpoint
// stores the first bit and expanded position after a 32-byte boundary.
u64 generation;
struct BlockIndex {
    struct Point { u16 bit, position; };
    const u8* block;
    int count;
    Point points[31];
};

BlockIndex* block_index(const u8* block) {
    constexpr int Log = 8;
    struct Cache {
        u64 generation;
        BlockIndex entries[1 << Log];
    };
    static thread_local std::unique_ptr<Cache> cache;
    if (!cache || cache->generation != generation)
    {
        cache = std::make_unique<Cache>();
        cache->generation = generation;
    }
    auto& e = cache->entries[((uintptr_t(block) >> 6) * HashFactor) >> (64 - Log)];
    if (e.block != block)
        e.block = block, e.count = 0;
    return &e;
}

// TB tables are compressed with canonical Huffman code. The compressed data is divided into
// blocks of size d->sizeofBlock, and each block stores a variable number of symbols.
// Each symbol represents either a WDL or a (remapped) DTZ value, or a pair of other symbols
// (recursively). If you keep expanding the symbols in a block, you end up with up to 65536
// WDL or DTZ values. Each symbol represents up to 256 values and will correspond after
// Huffman coding to at least 1 bit. So a block of 32 bytes corresponds to at most
// 32 x 8 x 256 = 65536 values. This maximum is only reached for tables that consist mostly
// of draws or mostly of wins, but such tables are actually quite common. In principle, the
// blocks in WDL tables are 64 bytes long (and will be aligned on cache lines). But for
// mostly-draw or mostly-win tables this can leave many 64-byte blocks only half-filled, so
// in such cases blocks are 32 bytes long. The blocks of DTZ tables are up to 1024 bytes long.
// The generator picks the size that leads to the smallest table. The "book" of symbols and
// Huffman codes are the same for all blocks in the table. A non-symmetric pawnless TB file
// will have one table for wtm and one for btm, a TB file with pawns will have tables per
// file a,b,c,d also, in this case, one set for wtm and one for btm.
int decompress_pairs(PairsData* d, u64 idx) {

    // First we need to locate the right block that stores the value at index "idx".
    // Because each block n stores blockLength[n] + 1 values, the index i of the block
    // that contains the value at position idx is:
    //
    //                    for (i = -1, sum = 0; sum <= idx; i++)
    //                        sum += blockLength[i + 1] + 1;
    //
    // This can be slow, so we use SparseIndex[] populated with a set of SparseEntry that
    // point to known indices into blockLength[]. Namely SparseIndex[k] is a SparseEntry
    // that stores the blockLength[] index and the offset within that block of the value
    // with index I(k), where:
    //
    //       I(k) = k * d->span + d->span / 2      (1)

    // First step is to get the 'k' of the I(k) nearest to our idx, using definition (1)
    u32 k = u32(idx / d->span);

    // Then we read the corresponding SparseIndex[] entry
    u32 block  = number<u32, LittleEndian>(&d->sparseIndex[k].block);
    int offset = number<u16, LittleEndian>(&d->sparseIndex[k].offset);

    // Now compute the difference idx - I(k). From the definition of k, we know that
    //
    //       idx = k * d->span + idx % d->span    (2)
    //
    // So from (1) and (2) we can compute idx - I(K):
    int diff = int(idx % d->span - d->span / 2);

    // Sum the above to offset to find the offset corresponding to our idx
    offset += diff;

    assert(d->blockLengthSize > 0);

    if (block >= d->blockLengthSize)
        block = d->blockLengthSize - 1;

    // Move to the previous/next block, until we reach the correct block that contains idx,
    // that is when 0 <= offset <= d->blockLength[block]
    while (offset < 0 && block > 0)
        offset += d->blockLength[--block] + 1;

    while (offset > d->blockLength[block] && block + 1 < d->blockLengthSize)
        offset -= d->blockLength[block++] + 1;

    // Resume at the last known symbol boundary at or before the target.
    u8*         start  = d->data + (u64(block) * d->sizeofBlock);
    BlockIndex* index  = d->sizeofBlock >= 128 ? block_index(start) : nullptr;
    const int   target = offset;
    int         bit    = 0;
    if (index && index->count)
    {
        int n = index->count;
        while (n && index->points[n - 1].position > offset)
            --n;
        if (n)
        {
            bit = index->points[n - 1].bit;
            offset -= index->points[n - 1].position;
        }
    }

    u8* ptr = start + (bit / 32) * 4;
    u64 buf64 = ptr + 8 <= d->dataEnd ? number<u64, BigEndian>(ptr) << (bit % 32) : 0;
    ptr += 8;
    int buf64Size = 64 - bit % 32;
    Sym sym;

    while (true)
    {
        // A prefix can span several short codes. Skip them together
        // unless the wanted value lies inside, or the first code is long.
        const u16 step = d->skip[buf64 >> (64 - PrefixBits)];
        int len = step & 15;
        if (len && offset >= (step >> 4))
            offset -= step >> 4;
        else
        {
            sym = d->decode(buf64, len, len ? 0 : step >> 4);
            if (offset <= d->symlen[sym])
                break;
            offset -= d->symlen[sym] + 1;
        }
        buf64 <<= len;        // Consume the just processed symbol
        buf64Size -= len;

        if (buf64Size <= 32)
        {  // Refill the buffer
            if (index && index->count < 31 && ptr - start >= 32 * (index->count + 1) + 4)
                index->points[index->count++] = {u16((ptr - start) * 8 - buf64Size), u16(target - offset)};
            buf64Size += 32;
            if (ptr + 4 <= d->dataEnd)
                buf64 |= u64(number<u32, BigEndian>(ptr)) << (64 - buf64Size);
            ptr += 4;
        }
    }

    // Descend to the leaf containing this offset. A folded leaf may
    // stand for a whole run of identical values.
    while (d->btree[sym].get<LR::Right>() != 0xFFF)
    {
        Sym left = d->btree[sym].get<LR::Left>();

        // If a symbol contains 36 sub-symbols (d->symlen[sym] + 1 = 36) and
        // expands in a pair (d->symlen[left] = 23, d->symlen[right] = 11), then
        // we know that, for instance, the tenth value (offset = 10) will be on
        // the left side because in Recursive Pairing child symbols are adjacent.
        if (offset < d->symlen[left] + 1)
            sym = left;
        else
        {
            offset -= d->symlen[left] + 1;
            sym = d->btree[sym].get<LR::Right>();
        }
    }

    return d->btree[sym].get<LR::Left>();
}

bool check_dtz_stm(TBTable<WDL>*, int, File) { return true; }

bool check_dtz_stm(TBTable<DTZ>* entry, int stm, File f) {

    auto flags = entry->get(stm, f)->flags;
    return (flags & TBFlag::STM) == stm || ((entry->key == entry->key2) && !entry->hasPawns);
}

// DTZ scores are sorted by frequency of occurrence and then assigned the
// values 0, 1, 2, ... in order of decreasing frequency. This is done for each
// of the four WDLScore values. The mapping information necessary to reconstruct
// the original values are stored in the TB file and read during map[] init.
WDLScore map_score(TBTable<WDL>*, File, int value, WDLScore) { return WDLScore(value - 2); }

int map_score(TBTable<DTZ>* entry, File f, int value, WDLScore wdl) {

    constexpr int WDLMap[] = {1, 3, 0, 2, 0};

    auto flags = entry->get(0, f)->flags;

    u8*  map = entry->map;
    u16* idx = entry->get(0, f)->map_idx;
    if (flags & TBFlag::Mapped)
    {
        if (flags & TBFlag::Wide)
            value = ((u16*) map)[idx[WDLMap[wdl + 2]] + value];
        else
            value = map[idx[WDLMap[wdl + 2]] + value];
    }

    // DTZ tables store distance to zero in number of moves or plies. We
    // want to return plies, so we have to convert to plies when needed.
    if ((wdl == WDLWin && !(flags & TBFlag::WinPlies))
        || (wdl == WDLLoss && !(flags & TBFlag::LossPlies)) || wdl == WDLCursedWin
        || wdl == WDLBlessedLoss)
        value *= 2;

    return value + 1;
}

    // A temporary fix for the compiler bug with vectorization. (#4450)
    #if defined(__clang__) && defined(__clang_major__) && __clang_major__ >= 15
        #define DISABLE_CLANG_LOOP_VEC _Pragma("clang loop vectorize(disable)")
    #else
        #define DISABLE_CLANG_LOOP_VEC
    #endif

// Compute a unique index out of a position and use it to probe the TB file. To
// encode k pieces of the same type and color, first sort the pieces by square in
// ascending order s1 <= s2 <= ... <= sk then compute the unique index as:
//
//      idx = Binomial[1][s1] + Binomial[2][s2] + ... + Binomial[k][sk]
//
template<typename T, typename Ret = typename T::Ret>
Ret do_probe_table(const Position& pos, T* entry, WDLScore wdl, ProbeState* result) {

    Square     squares[TBPIECES];
    u64        idx;
    int        next = 0, size = 0, leadPawnsCnt = 0;
    PairsData* d;
    Bitboard   b;
    File       tbFile = FILE_A;

    // A given TB entry like KRK has associated two material keys: KRvk and Kvkr.
    // If both sides have the same pieces keys are equal. In this case TB tables
    // only stores the 'white to move' case, so if the position to lookup has black
    // to move, we need to switch the color and flip the squares before to lookup.
    bool symmetricBlackToMove = (entry->key == entry->key2 && pos.side_to_move());

    // TB files are calculated for white as the stronger side. For instance, we
    // have KRvK, not KvKR. A position where the stronger side is white will have
    // its material key == entry->key, otherwise we have to switch the color and
    // flip the squares before to lookup.
    bool blackStronger = (pos.material_key() != entry->key);

    int flipColor   = (symmetricBlackToMove || blackStronger) * 8;
    int flipSquares = (symmetricBlackToMove || blackStronger) * 56;
    int stm         = (symmetricBlackToMove || blackStronger) ^ pos.side_to_move();

    // For pawns, TB files store 4 separate tables according if leading pawn is on
    // file a, b, c or d after reordering. The leading pawn is the one with maximum
    // MapPawns[] value, that is the one most toward the edges and with lowest rank.
    if (entry->hasPawns)
    {

        // In all the 4 tables, pawns are at the beginning of the piece sequence and
        // their color is the reference one. So we just pick the first one.
        Piece pc = Piece(entry->get(0, 0)->pieces[0] ^ flipColor);

        assert(type_of(pc) == PAWN);

        b = pos.pieces(color_of(pc), PAWN);
        do
            squares[size++] = pop_lsb(b) ^ flipSquares;
        while (b);

        leadPawnsCnt = size;

        std::swap(squares[0], *std::max_element(squares, squares + leadPawnsCnt, pawns_comp));

        tbFile = File(edge_distance(file_of(squares[0])));
    }

    // DTZ tables are one-sided, i.e. they store positions only for white to
    // move or only for black to move, so check for side to move to be stm,
    // early exit otherwise.
    if (!check_dtz_stm(entry, stm, tbFile))
        return *result = CHANGE_STM, Ret();

    d = entry->get(stm, tbFile);
    if (d->flags & TBFlag::SingleValue)
        return map_score(entry, tbFile, d->minSymLen, wdl);

    // Fetch squares directly in table order. Equal pieces are contiguous
    // and will be sorted within their group after mirroring.
    while (size < entry->pieceCount)
    {
        Piece pc = Piece(d->pieces[size] ^ flipColor);
        b = pos.pieces(color_of(pc), type_of(pc));
        do
            squares[size++] = pop_lsb(b) ^ flipSquares;
        while (b);
    }

    // Now we map again the squares so that the square of the lead piece is in
    // the triangle A1-D1-D4.
    if (file_of(squares[0]) > FILE_D)
    {
        DISABLE_CLANG_LOOP_VEC
        for (int i = 0; i < size; ++i)
            squares[i] = flip_file(squares[i]);
    }

    // Encode leading pawns starting with the one with minimum MapPawns[] and
    // proceeding in ascending order.
    if (entry->hasPawns)
    {
        idx = LeadPawnIdx[leadPawnsCnt][squares[0]];

        for (int i = 2; i < leadPawnsCnt; ++i)
            for (int j = i; j > 1 && pawns_comp(squares[j], squares[j - 1]); --j)
                std::swap(squares[j], squares[j - 1]);

        for (int i = 1; i < leadPawnsCnt; ++i)
            idx += Binomial[i][MapPawns[squares[i]]];

        goto encode_remaining;  // With pawns we have finished special treatments
    }

    // In positions without pawns, we further flip the squares to ensure leading
    // piece is below RANK_5.
    if (rank_of(squares[0]) > RANK_4)
    {
        DISABLE_CLANG_LOOP_VEC
        for (int i = 0; i < size; ++i)
            squares[i] = flip_rank(squares[i]);
    }

    // Look for the first piece of the leading group not on the A1-D4 diagonal
    // and ensure it is mapped below the diagonal.
    DISABLE_CLANG_LOOP_VEC
    for (int i = 0; i < d->groupLen[0]; ++i)
    {
        if (!off_A1H8(squares[i]))
            continue;

        if (off_A1H8(squares[i]) > 0)  // A1-H8 diagonal flip: SQ_A3 -> SQ_C1
        {
            DISABLE_CLANG_LOOP_VEC
            for (int j = i; j < size; ++j)
                squares[j] = Square(((squares[j] >> 3) | (squares[j] << 3)) & 63);
        }
        break;
    }

    // Encode the leading group.
    //
    // Suppose we have KRvK. Let's say the pieces are on square numbers wK, wR
    // and bK (each 0...63). The simplest way to map this position to an index
    // is like this:
    //
    //   index = wK * 64 * 64 + wR * 64 + bK;
    //
    // But this way the TB is going to have 64*64*64 = 262144 positions, with
    // lots of positions being equivalent (because they are mirrors of each
    // other) and lots of positions being invalid (two pieces on one square,
    // adjacent kings, etc.).
    // Usually the first step is to take the wK and bK together. There are just
    // 462 ways legal and not-mirrored ways to place the wK and bK on the board.
    // Once we have placed the wK and bK, there are 62 squares left for the wR
    // Mapping its square from 0..63 to available squares 0..61 can be done like:
    //
    //   wR -= (wR > wK) + (wR > bK);
    //
    // In words: if wR "comes later" than wK, we deduct 1, and the same if wR
    // "comes later" than bK. In case of two same pieces like KRRvK we want to
    // place the two Rs "together". If we have 62 squares left, we can place two
    // Rs "together" in 62 * 61 / 2 ways (we divide by 2 because rooks can be
    // swapped and still get the same position.)
    //
    // In case we have at least 3 unique pieces (including kings) we encode them
    // together.
    if (entry->hasUniquePieces)
    {

        int adjust1 = squares[1] > squares[0];
        int adjust2 = (squares[2] > squares[0]) + (squares[2] > squares[1]);

        // First piece is below a1-h8 diagonal. MapA1D1D4[] maps the b1-d1-d3
        // triangle to 0...5. There are 63 squares for second piece and 62
        // (mapped to 0...61) for the third.
        if (off_A1H8(squares[0]))
            idx = (MapA1D1D4[squares[0]] * 63 + (squares[1] - adjust1)) * 62 + squares[2] - adjust2;

        // First piece is on a1-h8 diagonal, second below: map this occurrence to
        // 6 to differentiate from the above case, rank_of() maps a1-d4 diagonal
        // to 0...3 and finally MapB1H1H7[] maps the b1-h1-h7 triangle to 0..27.
        else if (off_A1H8(squares[1]))
            idx = (6 * 63 + rank_of(squares[0]) * 28 + MapB1H1H7[squares[1]]) * 62 + squares[2]
                - adjust2;

        // First two pieces are on a1-h8 diagonal, third below
        else if (off_A1H8(squares[2]))
            idx = 6 * 63 * 62 + 4 * 28 * 62 + rank_of(squares[0]) * 7 * 28
                + (rank_of(squares[1]) - adjust1) * 28 + MapB1H1H7[squares[2]];

        // All 3 pieces on the diagonal a1-h8
        else
            idx = 6 * 63 * 62 + 4 * 28 * 62 + 4 * 7 * 28 + rank_of(squares[0]) * 7 * 6
                + (rank_of(squares[1]) - adjust1) * 6 + (rank_of(squares[2]) - adjust2);
    }
    else
        // We don't have at least 3 unique pieces, like in KRRvKBB, just map
        // the kings.
        idx = MapKK[MapA1D1D4[squares[0]]][squares[1]];

encode_remaining:
    idx *= d->groupIdx[0];
    Square* groupSq = squares + d->groupLen[0];

    // Encode remaining pawns and then pieces according to square, in ascending order
    bool remainingPawns = entry->hasPawns && entry->pawnCount[1];

    while (d->groupLen[++next])
    {
        for (int i = 1; i < d->groupLen[next]; ++i)
            for (int j = i; j > 0 && groupSq[j] < groupSq[j - 1]; --j)
                std::swap(groupSq[j], groupSq[j - 1]);
        u64 n = 0;

        // Map down a square if "comes later" than a square in the previous
        // groups (similar to what was done earlier for leading group pieces).
        for (int i = 0; i < d->groupLen[next]; ++i)
        {
            int adjust = 0;
            DISABLE_CLANG_LOOP_VEC
            for (Square* sq = squares; sq != groupSq; ++sq)
                adjust += groupSq[i] > *sq;
            n += Binomial[i + 1][groupSq[i] - adjust - 8 * remainingPawns];
        }

        remainingPawns = false;
        idx += n * d->groupIdx[next];
        groupSq += d->groupLen[next];
    }

    // Now that we have the index, decompress the pair and get the score
    return map_score(entry, tbFile, decompress_pairs(d, idx), wdl);
}

// Group together pieces that will be encoded together. The general rule is that
// a group contains pieces of the same type and color. The exception is the leading
// group that, in case of positions without pawns, can be formed by 3 different
// pieces (default) or by the king pair when there is not a unique piece apart
// from the kings. When there are pawns, pawns are always first in pieces[].
//
// As example KRKN -> KRK + N, KNNK -> KK + NN, KPPKP -> P + PP + K + K
//
// The actual grouping depends on the TB generator and can be inferred from the
// sequence of pieces in piece[] array.
template<typename T>
void set_groups(T& e, PairsData* d, int order[], File f) {

    int n = 0, firstLen = e.hasPawns ? 0 : e.hasUniquePieces ? 3 : 2;
    d->groupLen[n] = 1;

    // Number of pieces per group is stored in groupLen[], for instance in KRKN
    // the encoder will default on '111', so groupLen[] will be (3, 1).
    for (int i = 1; i < e.pieceCount; ++i)
        if (--firstLen > 0 || d->pieces[i] == d->pieces[i - 1])
            d->groupLen[n]++;
        else
            d->groupLen[++n] = 1;

    d->groupLen[++n] = 0;  // Zero-terminated

    // The sequence in pieces[] defines the groups, but not the order in which
    // they are encoded. If the pieces in a group g can be combined on the board
    // in N(g) different ways, then the position encoding will be of the form:
    //
    //           g1 * N(g2) * N(g3) + g2 * N(g3) + g3
    //
    // This ensures unique encoding for the whole position. The order of the
    // groups is a per-table parameter and could not follow the canonical leading
    // pawns/pieces -> remaining pawns -> remaining pieces. In particular the
    // first group is at order[0] position and the remaining pawns, when present,
    // are at order[1] position.
    bool pp          = e.hasPawns && e.pawnCount[1];  // Pawns on both sides
    int  next        = pp ? 2 : 1;
    int  freeSquares = 64 - d->groupLen[0] - (pp ? d->groupLen[1] : 0);
    u64  idx         = 1;

    for (int k = 0; next < n || k == order[0] || k == order[1]; ++k)
        if (k == order[0])  // Leading pawns or pieces
        {
            d->groupIdx[0] = idx;
            idx *= e.hasPawns ? LeadPawnsSize[d->groupLen[0]][f] : e.hasUniquePieces ? 31332 : 462;
        }
        else if (k == order[1])  // Remaining pawns
        {
            d->groupIdx[1] = idx;
            idx *= Binomial[d->groupLen[1]][48 - d->groupLen[0]];
        }
        else  // Remaining pieces
        {
            d->groupIdx[next] = idx;
            idx *= Binomial[d->groupLen[next]][freeSquares];
            freeSquares -= d->groupLen[next++];
        }

    d->groupIdx[n] = idx;
}

// In Recursive Pairing each symbol represents a pair of children symbols. So
// read d->btree[] symbols data and expand each one in his left and right child
// symbol until reaching the leaves that represent the symbol value.
enum SymColour : u8 {
    White,
    Grey,
    Black
};

u8 set_symlen(PairsData* d, Sym s, std::vector<u8>& colour, bool& invalid) {

    colour[s] = Grey;
    Sym sr    = d->btree[s].get<LR::Right>();

    if (sr == 0xFFF)
    {
        colour[s] = Black;
        return 0;
    }

    Sym sl = d->btree[s].get<LR::Left>();

    if (sl >= colour.size() || sr >= colour.size() || colour[sl] == Grey || colour[sr] == Grey)
    {
        invalid    = true;
        colour[s] = Black;
        return 0;
    }

    if (colour[sl] == White)
        d->symlen[sl] = set_symlen(d, sl, colour, invalid);

    if (colour[sr] == White)
        d->symlen[sr] = set_symlen(d, sr, colour, invalid);

    // A run of a single value can be read like a leaf. Keep its full
    // length for callers that skip it, or use it as the left subtree.
    if (d->btree[sl].get<LR::Right>() == 0xFFF
        && d->btree[sr].get<LR::Right>() == 0xFFF
        && d->btree[sl].get<LR::Left>() == d->btree[sr].get<LR::Left>())
        d->btree[s] = d->btree[sl];

    colour[s] = Black;
    return d->symlen[sl] + d->symlen[sr] + 1;
}

u8* set_sizes(PairsData* d, u8* data, const u8* end) {

    if (!fits(data, 1, 1, end))
        return nullptr;

    d->flags = *data++;

    if (d->flags & TBFlag::SingleValue)
    {
        d->blocksNum = d->blockLengthSize = 0;
        d->span = d->sparseIndexSize = 0;  // Broken MSVC zero-init

        if (!fits(data, 1, 1, end))
            return nullptr;

        d->minSymLen = *data++;  // Here we store the single value
        return data;
    }

    // groupLen[] is a zero-terminated list of group lengths, the last groupIdx[]
    // element stores the biggest index that is the tb size.
    u64 tbSize = d->groupIdx[std::find(d->groupLen, d->groupLen + 7, 0) - d->groupLen];

    if (!fits(data, 9, 1, end))
        return nullptr;

    if (data[0] >= 64 || data[1] >= 64)
        return nullptr;

    d->sizeofBlock     = 1ULL << *data++;
    d->span            = 1ULL << *data++;
    d->sparseIndexSize = usize((tbSize + d->span - 1) / d->span);  // Round up
    auto padding       = number<u8, LittleEndian>(data++);
    d->blocksNum       = number<u32, LittleEndian>(data);
    data += sizeof(u32);
    d->blockLengthSize = d->blocksNum + padding;  // Padded to ensure SparseIndex[]
                                                  // does not point out of range.
    d->maxSymLen = *data++;
    d->minSymLen = *data++;

    if (d->minSymLen == 0 || d->minSymLen > d->maxSymLen || d->maxSymLen >= 64)
        return nullptr;

    d->lowestSym = (Sym*) data;
    d->base64.resize(d->maxSymLen - d->minSymLen + 1);

    if (!fits(data, d->base64.size(), sizeof(Sym), end))
        return nullptr;

    // See https://en.wikipedia.org/wiki/Huffman_coding
    // The canonical code is ordered such that longer symbols (in terms of
    // the number of bits of their Huffman code) have a lower numeric value,
    // so that d->lowestSym[i] >= d->lowestSym[i+1] (when read as LittleEndian).
    // Starting from this we compute a base64[] table indexed by symbol length
    // and containing 64 bit values so that d->base64[i] >= d->base64[i+1].

    // Implementation note: we first cast the unsigned size_t "base64.size()"
    // to a signed int "base64_size" variable and then we are able to subtract 2,
    // avoiding unsigned overflow warnings.

    int base64_size = static_cast<int>(d->base64.size());
    for (int i = base64_size - 2; i >= 0; --i)
    {
        d->base64[i] = (d->base64[i + 1] + number<Sym, LittleEndian>(&d->lowestSym[i])
                        - number<Sym, LittleEndian>(&d->lowestSym[i + 1]))
                     / 2;

        if (d->base64[i] * 2 < d->base64[i + 1])
            return nullptr;
    }

    // Now left-shift by an amount so that d->base64[i] gets shifted 1 bit more
    // than d->base64[i+1] and given the above assert condition, we ensure that
    // d->base64[i] >= d->base64[i+1]. Moreover for any symbol s64 of length i
    // and right-padded to 64 bits holds d->base64[i-1] >= s64 >= d->base64[i].
    for (int i = 0; i < base64_size; ++i)
        d->base64[i] <<= 64 - i - d->minSymLen;  // Right-padding to 64 bits

    data += base64_size * sizeof(Sym);

    if (!fits(data, sizeof(u16), 1, end))
        return nullptr;

    const usize symlenSize = number<u16, LittleEndian>(data);
    data += sizeof(u16);

    if (symlenSize > SymCount || !fits(data, symlenSize, sizeof(LR), end))
        return nullptr;

    // Keep a single padding leaf for unused codes instead of reserving
    // all 4096 possible symbols in every table.
    d->btree.resize(symlenSize + 1);
    std::memcpy(d->btree.data(), data, symlenSize * sizeof(LR));
    d->btree.back() = LR{{0x00, 0xF0, 0xFF}};

    // The compression scheme used is "Recursive Pairing", that replaces the most
    // frequent adjacent pair of symbols in the source message by a new symbol,
    // reevaluating the frequencies of all of the symbol pairs with respect to
    // the extended alphabet, and then repeating the process.
    // See https://web.archive.org/web/20201106232444/http://www.larsson.dogma.net/dcc99.pdf
    d->symlen.assign(d->btree.size(), 0);
    std::vector<u8> colour(d->btree.size(), White);
    bool            invalid = false;

    for (Sym sym = 0; sym < symlenSize; ++sym)
        if (colour[sym] == White)
            d->symlen[sym] = set_symlen(d, sym, colour, invalid);

    if (invalid)
        return nullptr;

    // Low nibble = bits to skip, upper 12 bits = expanded positions.
    // If no complete code fits, store a lower bound on the code length
    // instead. The largest suffix gives the shortest possible code.
    d->skip.resize(1 << PrefixBits);
    for (unsigned i = 0; i < d->skip.size(); ++i)
    {
        u64 bits = u64(i) << (64 - PrefixBits);
        int used = 0, count = 0;
        while (used + d->minSymLen <= PrefixBits)
        {
            int len;
            Sym sym = d->decode(bits, len);
            if (used + len > PrefixBits)
                break;
            bits <<= len;
            used += len;
            count += d->symlen[sym] + 1;
        }
        if (used)
            d->skip[i] = u16((count << 4) | used);
        else
        {
            int len;
            d->decode(bits | (~u64(0) >> PrefixBits), len);
            d->skip[i] = u16((len - d->minSymLen) << 4);
        }
    }

    return data + symlenSize * sizeof(LR) + (symlenSize & 1);
}

u8* set_dtz_map(TBTable<WDL>&, u8* data, File, const u8*) { return data; }

u8* set_dtz_map(TBTable<DTZ>& e, u8* data, File maxFile, const u8* end) {

    e.map = data;

    for (File f = FILE_A; f <= maxFile; ++f)
    {
        auto flags = e.get(0, f)->flags;
        if (flags & TBFlag::Mapped)
        {
            if (flags & TBFlag::Wide)
            {
                data += uintptr_t(data) & 1;  // Word alignment, we may have a mixed table
                for (int i = 0; i < 4; ++i)
                {  // Sequence like 3,x,x,x,1,x,0,2,x,x
                    if (!fits(data, sizeof(u16), 1, end))
                        return nullptr;

                    e.get(0, f)->map_idx[i] = u16((u16*) data - (u16*) e.map + 1);

                    const u64 step = 2 * u64(number<u16, LittleEndian>(data)) + 2;
                    if (!fits(data, step, 1, end))
                        return nullptr;

                    data += step;
                }
            }
            else
            {
                for (int i = 0; i < 4; ++i)
                {
                    if (!fits(data, 1, 1, end))
                        return nullptr;

                    e.get(0, f)->map_idx[i] = u16(data - e.map + 1);

                    const u64 step = u64(*data) + 1;
                    if (!fits(data, step, 1, end))
                        return nullptr;

                    data += step;
                }
            }
        }
    }

    return data += uintptr_t(data) & 1;  // Word alignment
}

// Populate entry's PairsData records with data from the just memory-mapped file.
// Called at first access.
template<typename T>
bool set(T& e, u8* data, const u8* end) {

    PairsData* d;

    enum {
        Split    = 1,
        HasPawns = 2
    };

    if (!fits(data, 1, 1, end))
        return false;

    if (e.hasPawns != bool(*data & HasPawns) || (e.key != e.key2) != bool(*data & Split))
        return false;

    data++;  // First byte stores flags

    const int  sides   = T::Sides == 2 && (e.key != e.key2) ? 2 : 1;
    const File maxFile = e.hasPawns ? FILE_D : FILE_A;

    bool pp = e.hasPawns && e.pawnCount[1];  // Pawns on both sides

    assert(!pp || e.pawnCount[0]);

    for (File f = FILE_A; f <= maxFile; ++f)
    {

        for (int i = 0; i < sides; i++)
            *e.get(i, f) = PairsData();

        if (!fits(data, u64(1 + pp) + u64(e.pieceCount), 1, end))
            return false;

        int order[][2] = {{*data & 0xF, pp ? *(data + 1) & 0xF : 0xF},
                          {*data >> 4, pp ? *(data + 1) >> 4 : 0xF}};
        data += 1 + pp;

        for (int k = 0; k < e.pieceCount; ++k, ++data)
            for (int i = 0; i < sides; i++)
                e.get(i, f)->pieces[k] = Piece(i ? *data >> 4 : *data & 0xF);

        for (int i = 0; i < sides; ++i)
        {
            // Validate the piece groups once, before using their order to
            // extract entire bitboards in do_probe_table().
            d = e.get(i, f);
            int counts[PIECE_NB]{};
            Key key = 0;
            for (int k = 0; k < e.pieceCount; ++k)
            {
                Piece pc = d->pieces[k];
                if (type_of(pc) < PAWN || type_of(pc) > KING
                    || (counts[pc] && pc != d->pieces[k - 1]))
                    return false;
                key ^= Zobrist::material(pc, counts[pc]++);
            }
            if (key != e.key || (e.hasPawns && (type_of(d->pieces[0]) != PAWN
                || d->pieces[0] != e.get(0, FILE_A)->pieces[0])))
                return false;
            set_groups(e, d, order[i], f);
        }
    }

    data += uintptr_t(data) & 1;  // Word alignment

    for (File f = FILE_A; f <= maxFile; ++f)
        for (int i = 0; i < sides; i++)
            if (!(data = set_sizes(e.get(i, f), data, end)))
                return false;

    if (!(data = set_dtz_map(e, data, maxFile, end)))
        return false;

    for (File f = FILE_A; f <= maxFile; ++f)
        for (int i = 0; i < sides; i++)
        {
            (d = e.get(i, f))->sparseIndex = (SparseEntry*) data;

            if (!fits(data, d->sparseIndexSize, sizeof(SparseEntry), end))
                return false;

            data += d->sparseIndexSize * sizeof(SparseEntry);
        }

    for (File f = FILE_A; f <= maxFile; ++f)
        for (int i = 0; i < sides; i++)
        {
            (d = e.get(i, f))->blockLength = (u16*) data;

            if (!fits(data, d->blockLengthSize, sizeof(u16), end))
                return false;

            data += d->blockLengthSize * sizeof(u16);
        }

    for (File f = FILE_A; f <= maxFile; ++f)
        for (int i = 0; i < sides; i++)
        {
            data = (u8*) ((uintptr_t(data) + 0x3F) & ~0x3F);  // 64 byte alignment
            (d = e.get(i, f))->data = data;

            if (!fits(data, d->blocksNum, d->sizeofBlock, end))
                return false;

            data += d->blocksNum * d->sizeofBlock;
            d->dataEnd = data;
        }

    return true;
}

// If the TB file corresponding to the given position is already memory-mapped
// then return its base address, otherwise, try to memory map and init it. Called
// at every probe, memory map, and init only at first access. Function is thread
// safe and can be called concurrently.
template<TBType Type>
void* mapped(TBTable<Type>& e, const Position& pos) {

    static std::mutex mutex;
    // Because TB is the only usage of materialKey, check it here in debug mode
    assert(pos.material_key_is_ok());

    // Use 'acquire' to avoid a thread reading 'ready' == true while
    // another is still working. (compiler reordering may cause this).
    if (e.ready.load(std::memory_order_acquire))
        return e.baseAddress;  // Could be nullptr if file does not exist

    std::scoped_lock<std::mutex> lk(mutex);

    if (e.ready.load(std::memory_order_relaxed))  // Recheck under lock
        return e.baseAddress;

    // Pieces strings in decreasing order for each color, like ("KPP","KR")
    std::string fname, w, b;
    for (PieceType pt = KING; pt >= PAWN; --pt)
    {
        w += std::string(popcount(pos.pieces(WHITE, pt)), PieceToChar[pt]);
        b += std::string(popcount(pos.pieces(BLACK, pt)), PieceToChar[pt]);
    }

    fname =
      (e.key == pos.material_key() ? w + 'v' + b : b + 'v' + w) + (Type == WDL ? ".rtbw" : ".rtbz");

    usize size = 0;
    u8*   data = TBFile(fname).map(&e.baseAddress, &e.mapping, &size, Type);

    if (data && !set(e, data, (const u8*) e.baseAddress + size))
    {
        std::cerr << "Corrupted table in file " << fname << std::endl;
        exit(EXIT_FAILURE);
    }

    e.ready.store(true, std::memory_order_release);
    return e.baseAddress;
}

template<TBType Type, typename Ret = typename TBTable<Type>::Ret>
Ret probe_table(const Position& pos, ProbeState* result, WDLScore wdl = WDLDraw) {

    if (pos.count<ALL_PIECES>() == 2)  // KvK
        return Ret(WDLDraw);

    TBTable<Type>* entry = TBTables.get<Type>(pos.material_key());

    if (!entry || !mapped(*entry, pos))
        return *result = FAIL, Ret();

    return do_probe_table(pos, entry, wdl, result);
}

// For a position where the side to move has a winning capture it is not necessary
// to store a winning value so the generator treats such positions as "don't care"
// and tries to assign to it a value that improves the compression ratio. Similarly,
// if the side to move has a drawing capture, then the position is at least drawn.
// If the position is won, then the TB needs to store a win value. But if the
// position is drawn, the TB may store a loss value if that is better for compression.
// All of this means that during probing, the engine must look at captures and probe
// their results and must probe the position itself. The "best" result of these
// probes is the correct result for the position.
// DTZ tables do not store values when a following move is a zeroing winning move
// (winning capture or winning pawn move). Also, DTZ store wrong values for positions
// where the best move is an ep-move (even if losing). So in all these cases set
// the state to ZEROING_BEST_MOVE.
template<bool CheckZeroingMoves>
WDLScore search(Position& pos, ProbeState* result, const Move* legal = nullptr, int count = 0) {

    WDLScore value, bestValue = WDLLoss;

    const Color us        = pos.side_to_move();
    const bool  pawnMoves = CheckZeroingMoves && pos.pieces(us, PAWN);
    if (!pawnMoves && pos.count<ALL_PIECES>(~us) == 1)
    {
        *result = OK;
        return probe_table<WDL>(pos, result);
    }

    // ALL is EVASIONS in check, otherwise CAPTURES followed by QUIETS.
    // Keep that order (missing subtables can fail an individual capture).
    Move moves[MAX_MOVES];
    const bool capturesOnly = !legal && !pawnMoves && !pos.checkers();
    if (!legal)
    {
        legal = moves;
        count = int((capturesOnly ? generate<CAPTURES>(pos, moves) : generate<ALL>(pos, moves)) - moves);
    }

    int moveCount = 0;
    for (int i = 0; i < count; ++i)
    {
        const Move move = legal[i];
        if (!pos.capture(move) && (!CheckZeroingMoves || type_of(pos.moved_piece(move)) != PAWN))
            continue;

        moveCount++;

        pos.do_move(move);
        value = -search<false>(pos, result);
        pos.undo_move(move);

        if (*result == FAIL)
            return WDLDraw;

        if (value > bestValue)
        {
            bestValue = value;

            if (value >= WDLWin)
            {
                *result = ZEROING_BEST_MOVE;  // Winning DTZ-zeroing move
                return value;
            }
        }
    }

    // In case we have already searched all the legal moves we don't have to probe
    // the TB because the stored score could be wrong. For instance TB tables
    // do not contain information on position with ep rights, so in this case
    // the result of probe_wdl_table is wrong. Also in case of only capture
    // moves, for instance here 4K3/4q3/6p1/2k5/6p1/8/8/8 w - - 0 7, we have to
    // return with ZEROING_BEST_MOVE set.
    // CAPTURES includes non-capturing queen promotions. Only ask for
    // quiet moves when every move seen really was a capture.
    const bool noMoreMoves = moveCount && moveCount == count
                          && (!capturesOnly || generate<QUIETS>(pos, moves) == moves);

    if (noMoreMoves)
        value = bestValue;
    else
    {
        value = probe_table<WDL>(pos, result);

        if (*result == FAIL)
            return WDLDraw;
    }

    // DTZ stores a "don't care" value if bestValue is a win
    if (bestValue >= value)
        return *result = (bestValue > WDLDraw || noMoreMoves ? ZEROING_BEST_MOVE : OK), bestValue;

    return *result = OK, value;
}

// Raw probes are independent of history. Keep one atomic word per slot
// across search threads, leaving rule 50 and repetitions to the caller.
template<int Bits>
struct ProbeCache {
    std::atomic<u64> slots[1 << Bits]{};

    void clear() {
        for (auto& slot : slots)
            slot.store(0, std::memory_order_relaxed);
    }

    template<typename F>
    auto get(Position& pos, ProbeState* result, F probe) {
        if (pos.ep_square() != SQ_NONE || pos.can_castle(ANY_CASTLING)
            || pos.count<ALL_PIECES>() > TBPIECES)
            return probe();

        static_assert(14 + 10 * (TBPIECES - 2) <= 64 && PIECE_NB <= 16);
        // One sentinel, one turn bit, two 6-bit king squares and up to
        // five 10-bit (piece, square) pairs fit exactly in 64 bits.
        u64 key = (2 + pos.side_to_move()) * 4096 + pos.square<KING>(WHITE) * 64
                + pos.square<KING>(BLACK);
        for (Bitboard b = pos.pieces() ^ pos.pieces(KING); b;)
        {
            const Square sq = pop_lsb(b);
            key = (key << 10) | (pos.piece_on(sq) << 6) | unsigned(sq);
        }

        // An odd multiplier is a permutation modulo 2^64. The slot
        // selects the high Bits, so we can store ALL remaining key bits
        // alongside the score and state, without probabilistic hits.
        key *= HashFactor;
        auto& slot = slots[key >> (64 - Bits)];
        const u64 tag = key << Bits;
        constexpr int mask = (1 << Bits) - 1;
        constexpr int bias = 1 << (Bits - 3);
        const u64 word = slot.load(std::memory_order_relaxed);
        if (word && (word & ~u64(mask)) == tag)
        {
            *result = ProbeState(word & 3);
            return decltype(probe())(int(word & mask) / 4 - bias);
        }

        const auto score = probe();
        if ((*result == OK || *result == ZEROING_BEST_MOVE) && score >= -bias && score < bias)
            slot.store(tag | u64((score + bias) * 4 + *result), std::memory_order_relaxed);
        return score;
    }
};

ProbeCache<9> wdlCache;
ProbeCache<13> dtzCache;
}  // namespace


// Called at startup and after every change to
// "SyzygyPath" UCI option to (re)create the various tables. It is not thread
// safe, nor it needs to be.
void Tablebases::init(const std::string& paths) {

    ++generation;
    wdlCache.clear();
    dtzCache.clear();
    TBTables.clear();
    MaxCardinality = 0;
    TBFile::Paths.clear();

    if (!paths.empty())
    {
    #ifndef _WIN32
        constexpr char SepChar = ':';
    #else
        constexpr char SepChar = ';';
    #endif

        std::stringstream ss(paths);
        std::string       path;
        while (std::getline(ss, path, SepChar))
            if (!path.empty())
                TBFile::Paths.emplace_back(path_from_utf8(path));
    }

    if (TBFile::Paths.empty())
        return;

    // MapB1H1H7[] encodes a square below a1-h8 diagonal to 0..27
    int code = 0;
    for (Square s = SQ_A1; s <= SQ_H8; ++s)
        if (off_A1H8(s) < 0)
            MapB1H1H7[s] = code++;

    // MapA1D1D4[] encodes a square in the a1-d1-d4 triangle to 0..9
    std::vector<Square> diagonal;
    code = 0;
    for (Square s = SQ_A1; s <= SQ_D4; ++s)
        if (off_A1H8(s) < 0 && file_of(s) <= FILE_D)
            MapA1D1D4[s] = code++;

        else if (!off_A1H8(s) && file_of(s) <= FILE_D)
            diagonal.push_back(s);

    // Diagonal squares are encoded as last ones
    for (auto s : diagonal)
        MapA1D1D4[s] = code++;

    // MapKK[] encodes all the 462 possible legal positions of two kings where
    // the first is in the a1-d1-d4 triangle. If the first king is on the a1-d4
    // diagonal, the other one shall not be above the a1-h8 diagonal.
    std::vector<std::pair<int, Square>> bothOnDiagonal;
    code = 0;
    for (int idx = 0; idx < 10; idx++)
        for (Square s1 = SQ_A1; s1 <= SQ_D4; ++s1)
            if (MapA1D1D4[s1] == idx && (idx || s1 == SQ_B1))  // SQ_B1 is mapped to 0
            {
                for (Square s2 = SQ_A1; s2 <= SQ_H8; ++s2)
                    if ((Attacks::attacks_bb(KING, s1) | s1) & s2)
                        continue;  // Illegal position

                    else if (!off_A1H8(s1) && off_A1H8(s2) > 0)
                        continue;  // First on diagonal, second above

                    else if (!off_A1H8(s1) && !off_A1H8(s2))
                        bothOnDiagonal.emplace_back(idx, s2);

                    else
                        MapKK[idx][s2] = code++;
            }

    // Legal positions with both kings on a diagonal are encoded as last ones
    for (auto p : bothOnDiagonal)
        MapKK[p.first][p.second] = code++;

    // Binomial[] stores the Binomial Coefficients using Pascal rule. There
    // are Binomial[k][n] ways to choose k elements from a set of n elements.
    Binomial[0][0] = 1;

    for (int n = 1; n < 64; n++)               // Squares
        for (int k = 0; k < 6 && k <= n; ++k)  // Pieces
            Binomial[k][n] =
              (k > 0 ? Binomial[k - 1][n - 1] : 0) + (k < n ? Binomial[k][n - 1] : 0);

    // MapPawns[s] encodes squares a2-h7 to 0..47. This is the number of possible
    // available squares when the leading one is in 's'. Moreover the pawn with
    // highest MapPawns[] is the leading pawn, the one nearest the edge, and
    // among pawns with the same file, the one with the lowest rank.
    int availableSquares = 47;  // Available squares when lead pawn is in a2

    // Init the tables for the encoding of leading pawns group: with 7-men TB we
    // can have up to 5 leading pawns (KPPPPPK).
    for (int leadPawnsCnt = 1; leadPawnsCnt <= 5; ++leadPawnsCnt)
        for (File f = FILE_A; f <= FILE_D; ++f)
        {
            // Restart the index at every file because TB table is split
            // by file, so we can reuse the same index for different files.
            int idx = 0;

            // Sum all possible combinations for a given file, starting with
            // the leading pawn on rank 2 and increasing the rank.
            for (Rank r = RANK_2; r <= RANK_7; ++r)
            {
                Square sq = make_square(f, r);

                // Compute MapPawns[] at first pass.
                // If sq is the leading pawn square, any other pawn cannot be
                // below or more toward the edge of sq. There are 47 available
                // squares when sq = a2 and reduced by 2 for any rank increase
                // due to mirroring: sq == a3 -> no a2, h2, so MapPawns[a3] = 45
                if (leadPawnsCnt == 1)
                {
                    MapPawns[sq]            = availableSquares--;
                    MapPawns[flip_file(sq)] = availableSquares--;
                }
                LeadPawnIdx[leadPawnsCnt][sq] = idx;
                idx += Binomial[leadPawnsCnt - 1][MapPawns[sq]];
            }
            // After a file is traversed, store the cumulated per-file index
            LeadPawnsSize[leadPawnsCnt][f] = idx;
        }

    // Filter the material list with a single directory scan per path. Still
    // open candidates in path order, and fall back to probing every name
    // on directories that permit lookup but not listing.
    std::unordered_set<std::string> names;
    std::error_code ec;
    for (const auto& path : TBFile::Paths)
    {
        for (std::filesystem::directory_iterator it(path, ec), end; !ec && it != end; it.increment(ec))
        {
            const auto file = it->path().filename().native();
            if (file.size() < 9 || file.size() > TBPIECES + 6)
                continue;
            // Do not exclude case-insensitive filesystems. Only the
            // subsequent open of the canonical name decides availability.
            std::string name(file.begin(), file.end());
            for (char& ch : name)
                if (ch >= 'a' && ch <= 'z')
                    ch -= 'a' - 'A';
            const auto ext = name.substr(name.size() - 5);
            if (ext == ".RTBW" || ext == ".RTBZ")
                names.insert(name.substr(0, name.size() - 5));
        }
        if (ec)
        {
            names.clear();
            break;
        }
    }

    if (names.empty() && !ec)
        return TBTables.info();

    auto add = [&](std::initializer_list<PieceType> pieces) { TBTables.add(pieces, names); };

    // Add entries in TB tables if the corresponding ".rtbw" file exists
    for (PieceType p1 = PAWN; p1 < KING; ++p1)
    {
        add({KING, p1, KING});

        for (PieceType p2 = PAWN; p2 <= p1; ++p2)
        {
            add({KING, p1, p2, KING});
            add({KING, p1, KING, p2});

            for (PieceType p3 = PAWN; p3 < KING; ++p3)
                add({KING, p1, p2, KING, p3});

            for (PieceType p3 = PAWN; p3 <= p2; ++p3)
            {
                add({KING, p1, p2, p3, KING});

                for (PieceType p4 = PAWN; p4 <= p3; ++p4)
                {
                    add({KING, p1, p2, p3, p4, KING});

                    for (PieceType p5 = PAWN; p5 <= p4; ++p5)
                        add({KING, p1, p2, p3, p4, p5, KING});

                    for (PieceType p5 = PAWN; p5 < KING; ++p5)
                        add({KING, p1, p2, p3, p4, KING, p5});
                }

                for (PieceType p4 = PAWN; p4 < KING; ++p4)
                {
                    add({KING, p1, p2, p3, KING, p4});

                    for (PieceType p5 = PAWN; p5 <= p4; ++p5)
                        add({KING, p1, p2, p3, KING, p4, p5});
                }
            }

            for (PieceType p3 = PAWN; p3 <= p1; ++p3)
                for (PieceType p4 = PAWN; p4 <= (p1 == p3 ? p2 : p3); ++p4)
                    add({KING, p1, p2, KING, p3, p4});
        }
    }

    TBTables.info();
}

// Probe the WDL table for a particular position.
// If *result != FAIL, the probe was successful.
// The return value is from the point of view of the side to move:
// -2 : loss
// -1 : loss, but draw under 50-move rule
//  0 : draw
//  1 : win, but draw under 50-move rule
//  2 : win
WDLScore Tablebases::probe_wdl(Position& pos, ProbeState* result) {

    return probe_wdl(pos, result, nullptr, 0);
}

WDLScore Tablebases::probe_wdl(Position& pos, ProbeState* result, const Move* legal, int count) {
    *result = OK;
    return wdlCache.get(pos, result, [&] { return search<false>(pos, result, legal, count); });
}

// Probe the DTZ table for a particular position.
// If *result != FAIL, the probe was successful.
// The return value is from the point of view of the side to move:
//         n < -100 : loss, but draw under 50-move rule
// -100 <= n < -1   : loss in n ply (assuming 50-move counter == 0)
//        -1        : loss, the side to move is mated
//         0        : draw
//     1 < n <= 100 : win in n ply (assuming 50-move counter == 0)
//   100 < n        : win, but draw under 50-move rule
//
// The return value n can be off by 1: a return value -n can mean a loss
// in n+1 ply and a return value +n can mean a win in n+1 ply. This
// cannot happen for tables with positions exactly on the "edge" of
// the 50-move rule.
//
// This implies that if dtz > 0 is returned, the position is certainly
// a win if dtz + 50-move-counter <= 99. Care must be taken that the engine
// picks moves that preserve dtz + 50-move-counter <= 99.
//
// If n = 100 immediately after a capture or pawn move, then the position
// is also certainly a win, and during the whole phase until the next
// capture or pawn move, the inequality to be preserved is
// dtz + 50-move-counter <= 100.
//
// In short, if a move is available resulting in dtz + 50-move-counter <= 99,
// then do not accept moves leading to dtz + 50-move-counter == 100.
static int dtz_impl(Position& pos, ProbeState* result) {

    *result      = OK;
    WDLScore wdl = search<true>(pos, result);

    if (*result == FAIL || wdl == WDLDraw)  // DTZ tables don't store draws
        return 0;

    // DTZ stores a 'don't care value in this case, or even a plain wrong
    // one as in case the best move is a losing ep, so it cannot be probed.
    if (*result == ZEROING_BEST_MOVE)
        return dtz_before_zeroing(wdl);

    int dtz = probe_table<DTZ>(pos, result, wdl);

    if (*result == FAIL)
        return 0;

    if (*result != CHANGE_STM)
        return (dtz + 100 * (wdl == WDLBlessedLoss || wdl == WDLCursedWin)) * sign_of(wdl);

    // DTZ stores results for the other side, so we need to do a 1-ply search and
    // find the winning move that minimizes DTZ.
    int minDTZ = 0xFFFF;

    for (const Move move : MoveList<ALL>(pos))
    {
        bool zeroing = pos.capture(move) || type_of(pos.moved_piece(move)) == PAWN;

        pos.do_move(move);

        // For zeroing moves we want the dtz of the move _before_ doing it,
        // otherwise we will get the dtz of the next move sequence. Search the
        // position after the move to get the score sign (because even in a
        // winning position we could make a losing capture or go for a draw).
        dtz = zeroing ? -dtz_before_zeroing(search<false>(pos, result)) : -probe_dtz(pos, result);

        // If the move mates, force minDTZ to 1
        if (dtz == 1 && pos.checkers() && MoveList<ALL>(pos).size() == 0)
            minDTZ = 1;

        // Convert result from 1-ply search. Zeroing moves are already accounted
        // by dtz_before_zeroing() that returns the DTZ of the previous move.
        if (!zeroing)
            dtz += sign_of(dtz);

        // Skip the draws and if we are winning only pick positive dtz
        if (dtz < minDTZ && sign_of(dtz) == sign_of(wdl))
            minDTZ = dtz;

        pos.undo_move(move);

        if (*result == FAIL)
            return 0;
    }

    // When there are no legal moves, the position is mate: we return -1
    return minDTZ == 0xFFFF ? -1 : minDTZ;
}


int Tablebases::probe_dtz(Position& pos, ProbeState* result) {
    return dtzCache.get(pos, result, [&] { return dtz_impl(pos, result); });
}

// Use the DTZ tables to rank root moves.
//
// A return value false indicates that not all probes were successful.
bool Tablebases::root_probe(Position&                    pos,
                            Search::RootMoves&           rootMoves,
                            bool                         rule50,
                            bool                         rankDTZ,
                            const std::function<bool()>& time_abort) {

    ProbeState result = OK;

    // Obtain 50-move counter for the root position
    int cnt50 = pos.rule50_count();

    // Check whether a position was repeated since the last zeroing move.
    bool rep = pos.has_repeated();

    int dtz, bound = rule50 ? (MAX_DTZ / 2 - 100) : 1;

    // Probe and rank each move
    for (auto& m : rootMoves)
    {
        pos.do_move(m.pv[0]);

        // Calculate dtz for the current move counting from the root position
        if (pos.rule50_count() == 0)
        {
            // In case of a zeroing move, dtz is one of -101/-1/0/1/101
            WDLScore wdl = -probe_wdl(pos, &result);
            dtz          = dtz_before_zeroing(wdl);
        }
        else if ((rule50 && pos.is_draw(1)) || pos.is_repetition(1))
        {
            // In case a root move leads to a draw by repetition or 50-move rule,
            // we set dtz to zero. Note: since we are only 1 ply from the root,
            // this must be a true 3-fold repetition inside the game history.
            dtz = 0;
        }
        else
        {
            // Otherwise, take dtz for the new position and correct by 1 ply
            dtz = -probe_dtz(pos, &result);
            dtz = dtz > 0 ? dtz + 1 : dtz < 0 ? dtz - 1 : dtz;
        }

        // Make sure that a mating move is assigned a dtz value of 1
        if (pos.checkers() && dtz == 2 && MoveList<ALL>(pos).size() == 0)
            dtz = 1;

        pos.undo_move(m.pv[0]);

        if (time_abort() || result == FAIL)
            return false;

        // Better moves are ranked higher. Certain wins are ranked equally.
        // Losing moves are ranked equally unless a 50-move draw is in sight.
        int r    = dtz > 0 ? (dtz + cnt50 <= 99 && !rep ? MAX_DTZ - (rankDTZ ? dtz : 0)
                                                        : MAX_DTZ / 2 - (dtz + cnt50))
                 : dtz < 0 ? (-dtz * 2 + cnt50 < 100 ? -MAX_DTZ - (rankDTZ ? dtz : 0)
                                                     : -MAX_DTZ / 2 + (-dtz + cnt50))
                           : 0;
        m.tbRank = r;

        // Determine the score to be displayed for this move. Assign at least
        // 1 cp to cursed wins and let it grow to 49 cp as the positions gets
        // closer to a real win.
        m.tbScore = r >= bound ? VALUE_TB
                  : r > 0  ? Value((std::max(3, r - (MAX_DTZ / 2 - 200)) * int(PawnValue)) / 200)
                  : r == 0 ? VALUE_DRAW
                  : r > -bound
                    ? Value((std::min(-3, r + (MAX_DTZ / 2 - 200)) * int(PawnValue)) / 200)
                    : -VALUE_TB;
    }

    return true;
}


// Use the WDL tables to rank root moves.
// This is a fallback for the case that some or all DTZ tables are missing.
//
// A return value false indicates that not all probes were successful.
bool Tablebases::root_probe_wdl(Position& pos, Search::RootMoves& rootMoves, bool rule50) {

    static const int WDL_to_rank[] = {-MAX_DTZ, -MAX_DTZ + 101, 0, MAX_DTZ - 101, MAX_DTZ};

    ProbeState result = OK;
    WDLScore   wdl;


    // Probe and rank each move
    for (auto& m : rootMoves)
    {
        pos.do_move(m.pv[0]);

        if (pos.is_draw(1))
            wdl = WDLDraw;
        else
            wdl = -probe_wdl(pos, &result);

        pos.undo_move(m.pv[0]);

        if (result == FAIL)
            return false;

        m.tbRank = WDL_to_rank[wdl + 2];

        if (!rule50)
            wdl = wdl > WDLDraw ? WDLWin : wdl < WDLDraw ? WDLLoss : WDLDraw;
        m.tbScore = WDL_to_value[wdl + 2];
    }

    return true;
}

Config Tablebases::rank_root_moves(const Options&               options,
                                   Position&                    pos,
                                   Search::RootMoves&           rootMoves,
                                   bool                         rankDTZ,
                                   const std::function<bool()>& time_abort) {
    Config config;

    if (rootMoves.empty())
        return config;

    config.rootInTB    = false;
    config.useRule50   = options.rule50;
    config.probeDepth  = options.probeDepth;
    config.cardinality = options.probeLimit;

    bool dtz_available = true;

    // Tables with fewer pieces than SyzygyProbeLimit are searched with
    // probeDepth == DEPTH_ZERO
    if (config.cardinality > MaxCardinality)
    {
        config.cardinality = MaxCardinality;
        config.probeDepth  = 0;
    }

    if (config.cardinality >= pos.count<ALL_PIECES>() && !pos.can_castle(ANY_CASTLING))
    {
        // Use DTZ to rank the moves if checkmate is the only zeroing move
        rankDTZ = rankDTZ || pos.dtz_is_dtm();

        // Rank moves using DTZ tables, bail out if time_abort flags zeitnot
        config.rootInTB =
          root_probe(pos, rootMoves, options.rule50, rankDTZ, time_abort);

        if (!config.rootInTB && !time_abort())
        {
            // DTZ tables are missing; try to rank moves using WDL tables
            dtz_available   = false;
            config.rootInTB = root_probe_wdl(pos, rootMoves, options.rule50);
        }
    }

    if (config.rootInTB)
    {
        // Sort moves according to TB rank
        std::stable_sort(
          rootMoves.begin(), rootMoves.end(),
          [](const Search::RootMove& a, const Search::RootMove& b) { return a.tbRank > b.tbRank; });

        // Probe during search only if DTZ is not available and we are winning
        if (dtz_available || rootMoves[0].tbScore <= VALUE_DRAW)
            config.cardinality = 0;
    }
    else
    {
        // Clean up if root_probe() and root_probe_wdl() have failed
        for (auto& m : rootMoves)
            m.tbRank = 0;
    }

    return config;
}
}  // namespace Stockfish

#endif  // NO_TABLEBASES
