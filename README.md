# chessil

A CPU Monte Carlo tree search chess engine.

- **Search**: Lc0's PUCT tree search, multi-threaded, with proven-result
  propagation and tree reuse between moves.
- **Leaf value**: a Stockfish NNUE quiescence search, mapped to win/draw/loss by
  Stockfish's fitted WDL model. The quiescence search resolves the tactics that
  a cheap prior misses.
- **Prior**: a BT4-distilled additive table for quiet moves (five int8 lookups
  per move), and SEE and victim value for captures and promotions.
- **Endgames**: Syzygy WDL in the tree, DTZ ranking at the root.

## Build

    cd src
    make -j1 ARCH=x86-64-bmi2      # see the Makefile for other targets

The network is not embedded. Put `nn-f12a5c2e781c.nnue` next to the binary, or
set `EvalFile` to its path.

## Check

    ./chessil bench 5000           # deterministic with Threads=1: prints a signature
    ./chessil perft 5              # 4865609 from the start position

## License

GPL-3.0-or-later. See COPYING and AUTHORS.
