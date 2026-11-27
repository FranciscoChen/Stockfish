"""Convert the pinned V5 teacher to compact, material-routed V6 move rows.

Calibration uses frozen teacher probabilities from the packed first-pass corpus.
It estimates the mean legal-row quantization error, with a coarse fallback
for rare material classes and shrinkage for rarely observed moves.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import struct

import chess
import numpy as np
import torch

from train import MOVES, TEACHER

ROWS = 1858
CLASSES = 384
PHASE = np.arange(CLASSES) % 192 // 48


def material_class(board):
    band = (board.occupied.bit_count() - 1) // 4
    us = board.occupied_co[board.turn]
    queens = 2 * bool(board.queens & us) + bool(board.queens & ~us)
    half = chess.BB_FILES[0] | chess.BB_FILES[1] | chess.BB_FILES[2] | chess.BB_FILES[3]
    layout = 2 if not board.pawns else int(not (board.pawns & half and board.pawns & ~half))
    officers = board.occupied & ~(board.pawns | board.kings)
    many = max((officers & side).bit_count() for side in board.occupied_co) >= 2
    return (((band * 4 + queens) * 3 + layout) * 2 + many
            + 192 * int(not (board.rooks | board.queens)))


def scale(values):
    return 2 ** max(0, min(10, math.floor(math.log2(127 / float(np.abs(values).max())))))


class Stacks:
    def __init__(self, teacher):
        data = teacher.read_bytes()
        if hashlib.sha256(data).hexdigest() != TEACHER:
            raise ValueError('Unexpected V5 teacher checksum')
        weights = np.frombuffer(data, dtype='<i2', offset=16).astype(np.float32) / 4096
        end = 12300 * 128
        inputs = weights[:end].reshape(-1, 128)
        bias = weights[end:end + 128]
        heads = weights[end + 128:].reshape(4, 4101, 256)
        pairs = sorted(MOVES, key=MOVES.get)
        outputs = heads[:, [sq for sq, promo in pairs]] + heads[:, [4096 + promo for sq, promo in pairs]]
        self.si, self.so = scale(inputs), scale(outputs)
        self.inputs = np.rint(inputs * self.si).clip(-127, 127).astype('i1')
        self.bias = np.rint(bias * self.si).clip(-32767, 32767).astype('<i2')
        self.outputs = np.rint(outputs * self.so).clip(-127, 127).astype('i1')
        self.router = PHASE.astype('<u2')
        self.offsets = np.zeros((4, ROWS), dtype='<i2')
        self.input_tensor = torch.from_numpy(np.pad(self.inputs.astype(np.float32), ((0, 1), (0, 0))))
        self.bias_tensor = torch.from_numpy(self.bias.astype(np.float32))
        self.head_tensor = torch.from_numpy(self.outputs.astype(np.float32))

    def logits(self, features, ids, classes):
        phase = PHASE[classes]
        hidden = (self.input_tensor[features].sum(2) + self.bias_tensor).clamp(0, self.si)
        hidden = hidden.reshape(-1, 256)
        result = torch.empty(ids.shape, dtype=torch.float32)
        for head in np.unique(phase):
            mask = phase == head
            result[mask] = (hidden[mask] @ self.head_tensor[head].T).gather(1, torch.from_numpy(ids[mask]))
        table = self.router[classes]
        offsets = self.offsets[table[:, None], ids]
        return result.numpy() / (self.si * self.so) + offsets / 1024.

    def export(self, file):
        tmp = file.with_suffix('.partial')
        with tmp.open('wb') as stream:
            stream.write(struct.pack('<8sIIH',b'SFPOL6S\0',self.si,self.so,len(self.offsets)))
            for values in (self.router,self.inputs,self.bias,self.outputs,self.offsets):
                stream.write(values.tobytes())
        tmp.replace(file)


def calibrate(net, sums, counts, positions, *, detailed):
    # Both estimators are fitted exclusively on the train split.
    coarse = np.stack([sums[PHASE==p].sum(0)/(64+counts[PHASE==p].sum(0)) for p in range(4)])
    offsets = list(coarse)
    supported = np.flatnonzero(positions >= 1024) if detailed else []
    for key in supported:
        bias = (sums[key] + 64 * coarse[PHASE[key]]) / (counts[key] + 64)
        net.router[key] = len(offsets)
        offsets.append(bias)
    net.offsets = np.rint(np.asarray(offsets)*1024).clip(-32767,32767).astype('<i2')


def main():
    p = argparse.ArgumentParser()
    for name in ('teacher','corpus','out'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    total = json.loads((args.corpus/'packing.json').read_text())
    layouts = {'meta': ('<i2', (4,)), 'features': ('<i2', (2,40)),
               'moves': ('<i2', (218,)), 'probs': ('<f4', (218,))}
    data = {name: np.memmap(args.corpus/(name+'.bin'), mode='r', dtype=dtype,
                            shape=(total,*shape)) for name,(dtype,shape) in layouts.items()}
    if data['meta'].size * 2 != (args.corpus/'meta.bin').stat().st_size:
        raise ValueError('Incomplete packed teacher corpus')
    split = data['meta'][:,0]
    key = np.full(len(split), -1, dtype=np.int32)
    with sqlite3.connect((args.corpus.resolve()/'corpus.sqlite').as_uri()+'?mode=ro',uri=True) as db:
        for i,fen in db.execute('select rowid,fen from samples order by rowid'):
            if not 1 <= i <= total:
                raise ValueError('SQLite rows exceed packed corpus')
            key[i-1] = material_class(chess.Board(fen+' 0 1'))
    if (key < 0).any() or set(np.unique(split)) != {0, 1, 2}:
        raise ValueError('Missing FEN or incomplete training, selection or blind split')
    np.testing.assert_array_equal(PHASE[key], data['meta'][:, 1])
    args.out.mkdir(parents=True, exist_ok=True)
    net = Stacks(args.teacher)
    sums = np.zeros((CLASSES,ROWS))
    counts = np.zeros_like(sums)
    def run(which, fit=False):
        indices = np.flatnonzero(split==which)
        kl = hits = 0.
        for start in range(0,len(indices),256):
            ix = indices[start:start+256]
            n = data['meta'][ix,2]
            width = n.max()
            ids = data['moves'][ix,:width].astype('int64')
            target = data['probs'][ix,:width]
            valid = np.arange(width)<n[:,None]
            logits = net.logits(data['features'][ix].astype('int64'),ids,key[ix])
            logits[~valid] = -1e9
            pred = torch.from_numpy(logits).log_softmax(1).numpy()
            residual = np.log(target.clip(1e-30))-pred
            kl += (target*residual).sum()
            hits += (target.argmax(1)==pred.argmax(1)).sum()
            if fit:
                group = np.broadcast_to(key[ix,None],ids.shape)[valid]
                np.add.at(sums,(group,ids[valid]),residual[valid])
                np.add.at(counts,(group,ids[valid]),1)
        return dict(n=len(indices),kl=kl/len(indices),teacher_top1=hits/len(indices))
    net.export(args.out/'four-heads.policy')
    run(0,fit=True)
    base = dict(dev=run(1),blind=run(2))
    class_counts = np.bincount(key[split == 0], minlength=CLASSES)
    calibrate(net, sums, counts, class_counts, detailed=False)
    net.export(args.out/'coarse-bias.policy')
    coarse = dict(dev=run(1),blind=run(2))
    calibrate(net, sums, counts, class_counts, detailed=True)
    net.export(args.out/'material-bias.policy')
    calibrated = dict(dev=run(1),blind=run(2))
    variants = {'four-heads': base, 'coarse-bias': coarse, 'material-bias': calibrated}
    selected = min(variants, key=lambda name: variants[name]['dev']['kl'])
    report = dict(four_heads=base, coarse_bias=coarse, material_bias=calibrated,
                  bias_rows=len(net.offsets), selected=selected)
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))

if __name__=='__main__':
    main()
