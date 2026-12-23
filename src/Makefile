# SPDX-License-Identifier: GPL-3.0-or-later
# chessil build. The ARCH targets set the same feature macros as Stockfish's
# Makefile, which the imported NNUE and bitboard code are written against.
#
#   make -j1 ARCH=x86-64-bmi2      AVX2 + PEXT (Intel Haswell+, AMD Zen 3+)   [default]
#   make -j1 ARCH=x86-64-avx2      AVX2 without PEXT (AMD Zen 1/2: microcoded PEXT is slow)
#   make -j1 ARCH=x86-64-avx512    AVX-512 F/BW/DQ/VL + PEXT
#   make -j1 ARCH=x86-64-vnni512   AVX-512 VNNI + PEXT
#   make -j1 ARCH=x86-64-avx512icl Ice Lake / Zen 4+ AVX-512 + PEXT
#   make -j1 ARCH=x86-64-sse41     SSE4.1 + POPCNT
#   make -j1 ARCH=x86-64           SSE2 only: any 64-bit x86
#   make -j1 ARCH=armv8            64-bit ARM with NEON (Linux, Android, Windows on ARM)
#   make -j1 ARCH=armv8-dotprod    ARMv8.2+ with dot product (Graviton 2+, Ampere, Snapdragon X)
#   make -j1 ARCH=apple-silicon    Apple M1 and later
#   make -j1 ARCH=native           whatever this machine has (not portable)
#
# Works with GCC or Clang (macOS's g++ is Clang), on Linux, macOS and Windows
# (MSYS2/MinGW). Every target must give the same `chessil bench` signature.
#
# The network is loaded at run time (EvalFile), not embedded: it is 138 MB.

ARCH     ?= x86-64-bmi2
CXX      ?= g++
EXE      ?= chessil
NET      := nn-f12a5c2e781c.nnue

# Stockfish's build interface, as the chessil.com admin tests use it:
#   make -j1 build ARCH=x86-64-bmi2 COMP=gcc COMPCXX=g++-12 EXTRALDFLAGS=-static
# builds src/stockfish, a copy of chessil, and fetches the network beside it.
ifdef COMPCXX
	CXX := $(COMPCXX)
endif
ifeq ($(OS),Windows_NT)
	EXE := $(EXE).exe
endif
CLANG := $(shell $(CXX) --version 2>/dev/null | grep -qi clang && echo yes)
DEBUG    ?= no

SRCS = main.cpp uci.cpp search.cpp selfplay.cpp tree.cpp leaf.cpp policy.cpp \
       attacks.cpp bitboard.cpp evaluate.cpp memory.cpp misc.cpp movegen.cpp position.cpp \
       syzygy/tbprobe.cpp nnue/network.cpp nnue/nnue_accumulator.cpp nnue/nnue_misc.cpp \
       nnue/features/full_threats.cpp nnue/features/k32h3.cpp nnue/features/pp_3wide.cpp
OBJS = $(SRCS:.cpp=.o)

CXXFLAGS += -std=c++17 -Wall -Wextra -Wcast-qual -fno-exceptions -pthread \
            -DIS_64BIT -DNNUE_EMBEDDING_OFF
LDFLAGS  += -pthread $(EXTRALDFLAGS)

ifeq ($(DEBUG),yes)
	CXXFLAGS += -O1 -g -fsanitize=address,undefined
	LDFLAGS  += -fsanitize=address,undefined
else
	CXXFLAGS += -O3 -funroll-loops -fno-stack-protector -DNDEBUG -flto
	LDFLAGS  += -O3 -flto
	ifneq ($(CLANG),yes)
		CXXFLAGS += -flto-partition=one
		LDFLAGS  += -flto-partition=one
	endif
endif

SSE2   = -m64 -msse2 -DUSE_SSE2
SSE41  = -m64 -msse4.1 -mpopcnt -DUSE_POPCNT -DUSE_SSE2 -DUSE_SSSE3 -DUSE_SSE41
NEON   = -DUSE_NEON=8 -DUSE_POPCNT
AVX2   = $(SSE41) -mavx2 -mbmi -DUSE_AVX2
PEXT   = -mbmi2 -DUSE_PEXT
AVX512 = -mavx512f -mavx512bw -mavx512dq -mavx512vl -DUSE_AVX512

ifeq ($(ARCH),x86-64-bmi2)
	CXXFLAGS += $(AVX2) $(PEXT)
else ifeq ($(ARCH),x86-64-avx2)
	CXXFLAGS += $(AVX2)
else ifeq ($(ARCH),x86-64-avx512)
	CXXFLAGS += $(AVX2) $(PEXT) $(AVX512)
else ifeq ($(ARCH),x86-64-vnni512)
	CXXFLAGS += $(AVX2) $(PEXT) $(AVX512) -mavx512vnni -DUSE_VNNI
else ifeq ($(ARCH),x86-64-avx512icl)
	CXXFLAGS += $(AVX2) $(PEXT) $(AVX512) -mavx512cd -mavx512ifma -mavx512vbmi -mavx512vbmi2 \
	            -mavx512vpopcntdq -mavx512bitalg -mavx512vnni -mvpclmulqdq -mgfni -mvaes \
	            -DUSE_VNNI -DUSE_AVX512ICL
else ifeq ($(ARCH),x86-64-sse41)
	CXXFLAGS += $(SSE41)
else ifeq ($(ARCH),x86-64)
	CXXFLAGS += $(SSE2)
else ifeq ($(ARCH),armv8)
	CXXFLAGS += $(NEON) -march=armv8-a
else ifeq ($(ARCH),armv8-dotprod)
	CXXFLAGS += $(NEON) -DUSE_NEON_DOTPROD -march=armv8.2-a+dotprod
else ifeq ($(ARCH),apple-silicon)
	CXXFLAGS += $(NEON) -DUSE_NEON_DOTPROD -mcpu=apple-m1
else ifeq ($(ARCH),native)
# native: -march=native where the compiler has it (x86, Linux ARM), -mcpu=native otherwise.
	NATIVE := $(shell $(CXX) -march=native -E - </dev/null >/dev/null 2>&1 && echo -march=native || echo -mcpu=native)
	CXXFLAGS += $(NATIVE) $(shell $(CXX) $(NATIVE) -dM -E - </dev/null | awk ' \
	  /__x86_64__/{x86=1} /__AVX512F__/{a512=1} /__AVX512VNNI__/{vnni=1} /__AVX2__/{avx2=1} /__BMI2__/{bmi2=1} \
	  /__SSE2__/{sse2=1} /__SSE4_1__/{sse41=1} /__POPCNT__/{pop=1} /__ARM_NEON/{neon=1} /__ARM_FEATURE_DOTPROD/{dot=1} END { \
	  if (x86) printf "-m64 "; if (pop || neon) printf "-DUSE_POPCNT "; if (sse2) printf "-DUSE_SSE2 "; \
	  if (sse41) printf "-DUSE_SSSE3 -DUSE_SSE41 "; if (avx2) printf "-DUSE_AVX2 "; if (a512) printf "-DUSE_AVX512 "; \
	  if (vnni) printf "-DUSE_VNNI "; if (bmi2) printf "-DUSE_PEXT "; if (neon) printf "-DUSE_NEON=8 "; \
	  if (dot) printf "-DUSE_NEON_DOTPROD "}')
else
$(error Unknown ARCH '$(ARCH)': see the list at the top of this Makefile)
endif

all: $(EXE)

build: $(EXE) $(NET)
	cp $(EXE) stockfish$(suffix $(EXE))

$(NET):
	curl -fsSL --retry 3 -o $@.part https://tests.stockfishchess.org/api/nn/$@
	test "$$( (sha256sum 2>/dev/null || shasum -a 256) < $@.part | cut -c1-12)" = "$(word 2,$(subst -, ,$(basename $@)))"
	mv $@.part $@

$(EXE): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $(OBJS) $(LDFLAGS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

-include $(OBJS:.o=.d)

clean:
	rm -f $(EXE) stockfish stockfish.exe $(OBJS) $(OBJS:.o=.d)

.PHONY: all build clean
