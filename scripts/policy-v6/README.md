# V6 compact policy pilot

The engine reads `policy-v6.policy` beside its executable. The UCI option
`PolicyFile` accepts another export. Set it to `<empty>` for policy-off.
Use a new filename or restart the process when replacing weights.

The shared king-relative input has 12,300 features and 128 units per
perspective. The output has 1,858 rows of 256 signed bytes plus one
16-bit bias per move in each of four material buckets. Coordinates, rights
and EP are oriented separately for each king. Queen promotions reuse their
ordinary destination row. Each distinct underpromotion has its own row.
An eight-byte magic and two little-endian 32-bit power-of-two scales precede
the input rows (i8), input bias (i16), move rows (i8) and phase bias (i16).
The accumulator uses i32. V6 is independent of Stockfish's evaluation NNUE.

The move picker scores at most eight ordinary quiets within 2,048 history
points of the leader. It runs at eligible PV and expected cut nodes with
at least six plies remaining. The worker caches raw logits and updates
accumulators from the previous policy-scored board. Depth reductions use
master's normal search rules.

## Training

The trainer reuses the hybrid training checkout's V5 row preparation,
legal-move labels and teacher reader. Set PYTHONPATH to its policy directory.
With the existing PyTorch, NumPy and python-chess environment:

    python train.py --database /path/to/samples-v5.sqlite \
      --holdout /path/to/newnetwork-v5-256 --teacher /path/to/frozen-6257.policy \
      --work /path/to/v6-run --epochs 8

The database opens read-only. Ready train rows are deduplicated and checked
against both holdout files. The input and shared move matrix warm-start from
V5. Retained labels contribute 75% and unit-temperature teacher probabilities
25%, except that tablebase and Redis best moves retain their full weight.
Fake quantization starts after 32 updates. Epoch checkpoints include optimizer
state, data identity and the update count. Repeating the command with a larger
epoch limit resumes on the same dataset. The exported best policy minimizes
held-out cross-entropy.

The first pilot ran eight epochs on 15,911 distinct positions. Epoch six
had the lowest held-out cross-entropy. On the 2,000-position V5 holdout,
the selected export scored 26.25% top-1, 47.20% top-3 and 2.78037
cross-entropy. Frozen V5 scored 31.85%, 52.55% and 2.57601. A top-k hit
means at least one prediction is tied for the highest target probability.

`check-scores.py` exports a checkpoint and writes reference logits.
`check-scores.cpp` consumes them using the engine's scorer and verifies
quantization and incremental parity. Fixtures cover promotions, castling,
en passant, both colors and successive positions.

## Continuous training

On the training host the enabled user unit v6-continuous resumes a separate
training run from the epoch-six export, initially with fresh optimizer state.
It streams recent test91 games, deduplicates positions against the pilot,
holdout and stream ledger, and applies the existing opening-Q and next-ply
quality filters to later search distributions. Early positions require a
book label. Game-reached low-material samples require complete local Syzygy
labels. The learner validates each roughly 1,024-position batch against all
2,000 fixed holdout rows. Promotion requires cross-entropy improvement of
at least 0.002, top-1 and top-3 within 0.2 percentage points of the incumbent
or better, and no material bucket with at least 100 examples losing more
than 0.05 cross-entropy. These are validation champions, pending match tests.

The SQLite transaction couples the cursor and FEN ledger to the optimizer,
candidate and promotion records. The initial champion and eight latest
promotions are retained. The active validation champion is exported under
~/v6-policy/continuous/champion.policy. Training promotions do not update
the bundled default. Inspect the live log on the trainer with
`journalctl --user -u v6-continuous -f`.
