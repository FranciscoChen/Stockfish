#!/usr/bin/env python3
"""Convert Lc0 T91 LGS shards (huggingface.co/datasets/xushawn/t91-lgs) into
the JSON lines the quiet-l5 trainer reads:

    <tag> {"fen": "...", "moves": ["e2e4", ...], "probabilities": [0.31, ...]}

Probabilities are the root visit distribution of T91's self-play search over
all legal moves; the trainer keeps the quiet moves and renormalizes.

usage: t91_to_l5.py TAG [--limit N] [--exclude KEYS] [--dedupe-plies P] SHARD...

Needs tools/lgs.py from the dataset (numpy, zstandard, python-chess).
Only standard-chess games are used. Positions up to --dedupe-plies are kept
once per run, so the opening does not dominate.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lgs  # noqa: E402

STANDARD = 518
FILES = 'abcdefgh'


def uci(idx, black, pawns, kings):
    f, t, promo = lgs.policy_index_to_squares(idx, black)
    if not promo and (pawns >> f) & 1 and t // 8 in (0, 7):
        promo = 'n'  # lc0 encodes knight promotion as the plain pawn move
    if (kings >> f) & 1 and abs(t % 8 - f % 8) > 1:
        t = t - t % 8 + (6 if t > f else 2)  # lc0 castling is king to rook
    return FILES[f % 8] + str(f // 8 + 1) + FILES[t % 8] + str(t // 8 + 1) + promo


def key(fen):
    return ' '.join(fen.split()[:4])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('shards', nargs='+')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--exclude', help='file of position keys (FEN without counters) to skip')
    ap.add_argument('--dedupe-plies', type=int, default=24)
    args = ap.parse_args()

    exclude = set(Path(args.exclude).read_text().splitlines()) if args.exclude else set()
    seen = set()
    written = games = skipped = 0
    out = sys.stdout
    for path in args.shards:
        shard = lgs.Shard(path)
        for g in shard.games():
            if g.start_w != STANDARD or g.start_b != STANDARD:
                continue
            try:
                rp = lgs.replay(g.start_fen(), g.pos('played_idx'), fens=True, shredder=False)
            except lgs.ReplayError:
                skipped += 1
                continue
            games += 1
            counts = g.counts()
            exceptions = g.exceptions()
            for i in range(rp.n):
                legal = rp.legal[i]
                if len(legal) < 2 or i in exceptions:
                    continue
                c = counts[i]
                total = int(c.sum())
                if total == 0:
                    continue
                fen = rp.fens[i]
                k = key(fen)
                if k in exclude:
                    continue
                if rp.ply[i] < args.dedupe_plies:
                    if k in seen:
                        continue
                    seen.add(k)
                black, pawns, kings = bool(rp.black[i]), int(rp.bb[i][2]), int(rp.bb[i][7])
                moves = [uci(int(x), black, pawns, kings) for x in legal]
                probs = [round(int(n) / total, 6) for n in c]
                out.write(args.tag + ' ' + json.dumps({'fen': fen, 'moves': moves, 'probabilities': probs}) + '\n')
                written += 1
                if args.limit and written >= args.limit:
                    break
            if args.limit and written >= args.limit:
                break
        shard.close()
        if args.limit and written >= args.limit:
            break
    print(f'converted games {games} positions {written} replay-skipped {skipped}', file=sys.stderr)


if __name__ == '__main__':
    main()
