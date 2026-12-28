# chessil

A CPU Monte Carlo tree search chess engine.

- **Search**: Lc0's PUCT tree search, multi-threaded, with proven-result
  propagation and tree reuse between moves.
- **Leaf value**: a small network (`src/astra/board.h`, 1.1 MB) after a quiescence
  search; one unbounded number, win - loss is its tanh.
- **Prior**: a policy network of 0.4 MB (`src/astra/policy.h`) that reads the value
  network's own layers and scores every legal move.
- **Opening priors**: positions in a Polyglot book get the book's priors. The
  default, `bt4_it332_policy.bin` (from `tools/policy-book` in chessil.com), holds
  BT4's raw priors for every legal move to ply 16 and is used exactly. Books with
  only some moves (ordinary Polyglot books) are blended with the policy by
  `PolicyBookMix`; `PolicyBookPlies` bounds the lookups. Set `PolicyBook` to
  `<empty>` to disable.
- **Endgames**: Syzygy WDL in the tree, DTZ ranking at the root.

## Build

    cd src
    make -j1 profile-build         # for this machine; see the Makefile for others

Both networks are embedded (`src/astra/nets.bin`); the option `Nets` loads others.

## Check

    ./chessil bench 5000           # deterministic with Threads=1: prints a signature
    ./chessil perft 5              # 4865609 from the start position

## License

GPL-3.0-or-later. See COPYING and AUTHORS.
