# SPDX-License-Identifier: GPL-3.0-or-later
# chessil build. The ARCH targets set the same feature macros as Stockfish's
# Makefile, which the imported NNUE and bitboard code are written against.
#
#   make -j1                       ARCH=native: everything this machine has (not portable) [default]
#   make -j1 profile-build         the same, optimized with a profile of `chessil bench` (faster)
#   make -j1 ARCH=...              for other machines:
#     x86-64-avx512icl  Ice Lake / Zen 4+: AVX-512 with VBMI2, GFNI... + PEXT
#     x86-64-vnni512    AVX-512 VNNI + PEXT (Cascade Lake)
#     x86-64-avx512     AVX-512 F/BW/DQ/VL + PEXT (Skylake-X)
#     x86-64-avxvnni    AVX2 + AVX-VNNI + PEXT (Alder Lake+)
#     x86-64-bmi2       AVX2 + PEXT (Intel Haswell+, AMD Zen 3+)
#     x86-64-avx2       AVX2 without PEXT (AMD Zen 1/2: microcoded PEXT is slow)
#     x86-64-sse41      SSE4.1 + POPCNT
#     x86-64-ssse3      SSSE3 (Core 2)
#     x86-64            SSE2 only: any 64-bit x86
#     armv8             64-bit ARM with NEON (Linux, Android, Windows on ARM)
#     armv8-dotprod     ARMv8.2+ with dot product (Graviton 2+, Ampere, Snapdragon X)
#     apple-silicon     Apple M1 and later
#     loongarch64-lasx, loongarch64-lsx, riscv64-rvv (RVV 1.0)
#     general-64        any 64-bit CPU: no vector code of ours
#
# Works with GCC or Clang (macOS's g++ is Clang), on Linux, macOS and Windows
# (MSYS2/MinGW). Every target must give the same `chessil bench` signature.
#
# The network is loaded at run time (EvalFile), not embedded: it is 138 MB.

ARCH     ?= native
CXX      ?= g++
EXE      ?= chessil
NET      := nn-f12a5c2e781c.nnue

# Stockfish's build interface, as the chessil.com admin tests use it:
#   make -j1 build ARCH=x86-64-bmi2 COMP=gcc COMPCXX=g++-12 EXTRALDFLAGS=-static
# builds src/chessil and fetches the network beside it.
ifdef COMPCXX
	CXX := $(COMPCXX)
endif
ifeq ($(OS),Windows_NT)
	EXE := $(EXE).exe
endif
CLANG := $(shell $(CXX) --version 2>/dev/null | grep -qi clang && echo yes)
DEBUG    ?= no

SRCS = main.cpp uci.cpp search.cpp selfplay.cpp tree.cpp leaf.cpp policy.cpp move_policy.cpp \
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
SSSE3  = -m64 -mssse3 -DUSE_SSE2 -DUSE_SSSE3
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
else ifeq ($(ARCH),x86-64-avxvnni)
	CXXFLAGS += $(AVX2) $(PEXT) -mavxvnni -DUSE_VNNI -DUSE_AVXVNNI
else ifeq ($(ARCH),x86-64-ssse3)
	CXXFLAGS += $(SSSE3)
else ifeq ($(ARCH),loongarch64-lasx)
	CXXFLAGS += -mlasx -DUSE_LASX -DUSE_LSX
else ifeq ($(ARCH),loongarch64-lsx)
	CXXFLAGS += -mlsx -DUSE_LSX
else ifeq ($(ARCH),riscv64-rvv)
	CXXFLAGS += -march=rv64gcv -DUSE_RVV
else ifeq ($(ARCH),general-64)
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
# The compiler's own macros say what this CPU has. -march=native where it exists
# (x86, Linux ARM), else -mcpu=native, else the compiler's baseline.
	NATIVE := $(shell for f in -march=native -mcpu=native; do \
	  $(CXX) $$f -E - </dev/null >/dev/null 2>&1 && { echo $$f; break; }; done)
	CXXFLAGS += $(NATIVE) $(shell $(CXX) $(NATIVE) -dM -E - </dev/null | awk ' \
	  {has[$$2]=1} function on(m) {return ("__" m "__") in has || ("__" m) in has} function use(f) {printf "-DUSE_" f " "} END { \
	  if (on("x86_64")) { printf "-m64 "; use("SSE2"); \
	    if (on("SSSE3")) use("SSSE3"); if (on("SSE4_1")) use("SSE41"); if (on("POPCNT")) use("POPCNT"); \
	    if (on("AVX2")) use("AVX2"); \
	    if (on("BMI2") && !on("znver1") && !on("znver2") && !on("bdver4")) use("PEXT"); \
	    if (on("AVX512F") && on("AVX512BW") && on("AVX512DQ") && on("AVX512VL")) { use("AVX512"); \
	      if (on("AVX512VNNI")) { use("VNNI"); \
	        if (on("AVX512VBMI") && on("AVX512VBMI2") && on("AVX512IFMA") && on("AVX512BITALG") \
	            && on("AVX512VPOPCNTDQ") && on("GFNI") && on("VAES") && on("VPCLMULQDQ")) use("AVX512ICL") } } \
	    else if (on("AVXVNNI")) { use("VNNI"); use("AVXVNNI") } } \
	  else if (on("aarch64")) { printf "-DUSE_NEON=8 "; use("POPCNT"); if (on("ARM_FEATURE_DOTPROD")) use("NEON_DOTPROD") } \
	  else if (on("loongarch_asx")) { use("LASX"); use("LSX") } \
	  else if (on("loongarch_sx")) use("LSX"); \
	  else if (on("riscv_v")) use("RVV") }')
else
$(error Unknown ARCH '$(ARCH)': see the list at the top of this Makefile)
endif

CXXFLAGS += -DARCH=$(ARCH)

# profile-build's two passes. RUN: what starts a cross-built program (an emulator).
PROFDATA ?= $(shell command -v llvm-profdata || xcrun -f llvm-profdata 2>/dev/null)
ifeq ($(PROFILE),make)
	PGO = $(if $(CLANG),-fprofile-instr-generate,-fprofile-generate -fprofile-update=atomic)
else ifeq ($(PROFILE),use)
	PGO = $(if $(CLANG),-fprofile-instr-use=chessil.profdata,-fprofile-use -fprofile-correction -Wno-missing-profile)
endif
CXXFLAGS += $(PGO)

# GCC loses the RVV intrinsics' types in link-time optimization.
ifneq ($(findstring USE_RVV,$(CXXFLAGS)),)
	CXXFLAGS += -fno-lto
endif

all: $(EXE)

build: $(EXE) $(NET)

$(NET):
	curl -fsSL --retry 3 -o $@.part https://tests.stockfishchess.org/api/nn/$@
	test "$$( (sha256sum 2>/dev/null || shasum -a 256) < $@.part | cut -c1-12)" = "$(word 2,$(subst -, ,$(basename $@)))"
	mv $@.part $@

$(EXE): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $(OBJS) $(LDFLAGS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

-include $(OBJS:.o=.d)

profile-build:
	$(MAKE) clean
	$(MAKE) $(EXE) PROFILE=make
	LLVM_PROFILE_FILE=chessil.profraw $(RUN) ./$(EXE) bench > /dev/null
	$(if $(CLANG),$(PROFDATA) merge -o chessil.profdata chessil.profraw)
	rm -f $(EXE) $(OBJS)
	$(MAKE) build PROFILE=use
	rm -f $(OBJS:.o=.gcda) chessil.profraw chessil.profdata

clean:
	rm -f $(EXE) $(OBJS) $(OBJS:.o=.d) $(OBJS:.o=.gcda) chessil.profraw chessil.profdata

.PHONY: all build profile-build clean
