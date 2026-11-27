"""Export a checkpoint and emit reference logits for check-scores.cpp."""
import argparse
import random

import chess
import torch
from train import IncrementalPolicy, Policy, encode


@torch.no_grad()
def run():
    p = argparse.ArgumentParser()
    for name in ('teacher', 'checkpoint', 'export'):
        p.add_argument('--' + name, required=True)
    args = p.parse_args()
    model = Policy(IncrementalPolicy.read(args.teacher))
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True)['model'])
    from pathlib import Path
    model.export(Path(args.export))
    boards = [chess.Board(fen) for fen in (
        'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1',
        'r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1',
        '4k3/P7/8/8/8/8/7p/4K3 w - - 0 1',
        '4k3/P7/8/8/8/8/7p/4K3 b - - 0 1',
        '4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1',
        'k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1')]
    rng = random.Random(6257)
    board = chess.Board()
    for _ in range(100):
        moves = list(board.legal_moves)
        if len(moves) < 2:
            break
        boards.append(board.copy(stack=False))
        board.push(rng.choice(moves))
    for board in boards:
        moves = list(board.legal_moves)
        row = encode(dict(fen=board.fen(en_passant='fen'), moves=[moves[0].uci()]))
        scores = model([row], True)[0]
        fields = []
        for move, score in zip(moves, scores):
            dest = move.to_square
            kind = 0
            if board.is_castling(move):
                dest = chess.square(7 if board.is_kingside_castling(move) else 0,
                                    chess.square_rank(move.from_square))
                kind = 3
            elif board.is_en_passant(move):
                kind = 2
            elif move.promotion:
                kind = 1
            raw = kind << 14 | ((move.promotion or 2) - 2) << 12 | move.from_square << 6 | dest
            fields.extend((str(raw), str(float(score))))
        print(board.fen(en_passant='legal'))
        print(' '.join(fields))


if __name__ == '__main__':
    run()
