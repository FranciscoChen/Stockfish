# chessil

A CPU Monte Carlo tree search chess engine.

- **Search**: Lc0's PUCT tree search, multi-threaded, with proven-result
  propagation and tree reuse between moves.
- **Leaf value**: a Stockfish NNUE quiescence search, mapped to win/draw/loss by
  Stockfish's fitted WDL model. The quiescence search resolves the tactics that
  a cheap prior misses.
- **Prior**: a BT4-distilled additive table (222 KiB, six int8 lookups per
  move) covering every legal move. Its features come from attack maps the
  position already holds; `tools/policy_train.cpp` trains it with the same
  feature code, and `tools/export_policy.py` writes `src/policy_weights.h`.
- **Opening priors**: positions in a Polyglot book get the book's priors. The
  default, `bt4_it332_policy.bin` (from `tools/policy-book` in chessil.com), holds
  BT4's raw priors for every legal move to ply 16 and is used exactly. Books with
  only some moves (ordinary Polyglot books) are blended with the table by
  `PolicyBookMix`; `PolicyBookPlies` bounds the lookups. Set `PolicyBook` to
  `<empty>` to disable.
- **Endgames**: Syzygy WDL in the tree, DTZ ranking at the root.

## Build

    cd src
    make -j1 profile-build         # for this machine; see the Makefile for others

The network is not embedded. Put `nn-f12a5c2e781c.nnue` next to the binary, or
set `EvalFile` to its path.

## Check

    ./chessil bench 5000           # deterministic with Threads=1: prints a signature
    ./chessil perft 5              # 4865609 from the start position

## License

GPL-3.0-or-later. See COPYING and AUTHORS.
