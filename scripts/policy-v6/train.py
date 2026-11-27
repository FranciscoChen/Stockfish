"""Train the compact V6 policy against retained V5 labels and the frozen teacher.

Set PYTHONPATH to the V5 policy/ directory for its canonical row preparation.
"""
import argparse
import hashlib
import json
import math
import random
import sqlite3
import struct
from pathlib import Path

import chess
import torch
from torch import nn
from incremental_policy import IncrementalPolicy
from train_redis_v4 import prepare

TEACHER = '7a702165ba92072006f99708a16aeb60508130d9044412a17a29ad526b04008e'
WIDTH = 256
HALF = 128
ROWS = 1858
FEATURES = 12300


def move_table():
    result = {}
    for origin in range(64):
        for dest in range(64):
            dx = abs(origin % 8 - dest % 8)
            dy = abs(origin // 8 - dest // 8)
            if origin != dest and (dx == 0 or dy == 0 or dx == dy or dx * dy == 2):
                result[origin * 64 + dest, 0] = len(result)
    for origin in range(48, 56):
        for dest in range(56, 64):
            if abs(origin % 8 - dest % 8) <= 1:
                for promotion in (1, 2, 3):
                    result[origin * 64 + dest, promotion] = len(result)
    assert len(result) == ROWS
    return result


MOVES = move_table()


def quantize(value, scale, low, high):
    rounded = (value * scale).round().clamp(low, high) / scale
    return value + (rounded - value).detach()


class Policy(nn.Module):
    def __init__(self, teacher):
        super().__init__()
        self.input = nn.Embedding.from_pretrained(teacher.input.weight.detach().clone(), freeze=False)
        self.bias = nn.Parameter(teacher.bias.detach().clone())
        mean = torch.stack([h.weight.detach() for h in teacher.heads]).mean(0)
        weights = torch.stack([mean[row] + mean[4096 + promo] for row, promo in MOVES])
        self.output = nn.Embedding.from_pretrained(weights, freeze=False)
        self.phase = nn.Parameter(torch.zeros(4, ROWS))
        # Fixed power-of-two scales make Python/C++ integer parity exact.
        self.scales = [2 ** max(0, min(10, math.floor(math.log2(127 / float(w.abs().max())))))
                       for w in (self.input.weight.detach(), weights)]

    def forward(self, batch, qat):
        si, so = self.scales
        features = [side for row in batch for side in row['_v4_features']]
        indices = torch.tensor([idx for side in features for idx in side])
        lengths = torch.tensor([len(side) for side in features])
        gathered = self.input(indices)
        if qat:
            gathered = quantize(gathered, si, -127, 127)
        bias = quantize(self.bias, si, -32767, 32767) if qat else self.bias
        hidden = (torch.segment_reduce(gathered, 'sum', lengths=lengths) + bias).clamp(0, 1)
        hidden = hidden.reshape(len(batch), 1, WIDTH)
        maximum = max(len(row['_v6']) for row in batch)
        ids = torch.tensor([r['_v6'] + [0] * (maximum-len(r['_v6'])) for r in batch])
        lengths = torch.tensor([len(r['_v6']) for r in batch])
        weights = self.output(ids)
        offsets = self.phase[torch.tensor([r['_v5_bucket'] for r in batch])[:, None], ids]
        if qat:
            weights = quantize(weights, so, -127, 127)
            offsets = quantize(offsets, 1024, -32767, 32767)
        scores = (weights * hidden).sum(2) + offsets
        return scores.masked_fill(torch.arange(maximum) >= lengths[:, None], -1e9)

    @torch.no_grad()
    def export(self, path):
        si, so = self.scales
        tmp = path.with_suffix('.partial')
        with tmp.open('wb') as out:
            out.write(struct.pack('<8sII', b'SFPOLI6\0', si, so))
            for weight, scale, dtype, limit in [(self.input.weight, si, 'i1', 127),
                    (self.bias, si, '<i2', 32767), (self.output.weight, so, 'i1', 127),
                    (self.phase, 1024, '<i2', 32767)]:
                out.write((weight * scale).round().clamp(-limit, limit).numpy().astype(dtype).tobytes())
        tmp.replace(path)


def encode(raw):
    # Current master retains the EP feature only if at least one legal EP
    # capture exists. V5 historically used the pseudo-legal convention.
    row = prepare(raw)
    board = chess.Board(raw['fen'])
    if board.has_pseudo_legal_en_passant() and not board.has_legal_en_passant():
        row['_v4_features'] = [[f for f in side if f < 12292] for side in row['_v4_features']]
    row['_v6'] = [MOVES[square, 0 if promo in (4096, 4100) else promo - 4096]
                  for square, promo in row['_v4_moves']]
    return row


def key(row):
    return ' '.join(row['fen'].split()[:4])


@torch.no_grad()
def evaluate(model, rows):
    ce = hits = 0
    for start in range(0, len(rows), 32):
        chunk = rows[start:start+32]
        logits = model(chunk, True)
        for scores, row in zip(logits, chunk):
            targets = torch.tensor(row['targets'])
            scores = scores[:len(targets)]
            ce -= float(targets @ scores.log_softmax(0))
            hits += int(targets[scores.argmax()] == targets.max())
    return {'ce': ce/len(rows), 'top1': hits/len(rows)}


def main():
    parser = argparse.ArgumentParser()
    for arg in ('database','holdout','teacher','work'):
        parser.add_argument('--'+arg, required=True, type=Path)
    parser.add_argument('--epochs', type=int, default=8)
    args = parser.parse_args()
    if hashlib.sha256(args.teacher.read_bytes()).hexdigest() != TEACHER:
        raise ValueError('Frozen teacher checksum mismatch')
    torch.set_num_threads(1)
    torch.manual_seed(6257)
    teacher = IncrementalPolicy.read(args.teacher).eval().requires_grad_(False)
    model = Policy(teacher)
    optimizer = torch.optim.Adam([{'params':model.input.parameters(),'lr':0.00004},
                                   {'params':[model.bias,model.output.weight,model.phase],'lr':0.0003}])
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    validation = []
    for filename in ('validation.json','tablebase-validation.json'):
        validation.extend(json.loads((args.holdout/filename).read_text()))
    seen = {key(row) for row in validation}
    train = []
    db = sqlite3.connect(args.database.resolve().as_uri()+'?mode=ro', uri=True)
    # Respect the producer's split, never consume its queue or modify its ledger.
    for (payload,) in db.execute("SELECT row FROM positions WHERE split='train' AND status='ready' ORDER BY key"):
        row = json.loads(payload)
        if key(row) not in seen:
            seen.add(key(row))
            train.append(payload)
    db.close()
    fingerprint = hashlib.sha256(('\n'.join(train)+json.dumps(validation,sort_keys=True)).encode()).hexdigest()
    if not train or not validation:
        raise RuntimeError('Empty training or validation split')
    validation = [encode(row) for row in validation]
    checkpoint = work/'latest.pt'
    start = steps = 0
    best = math.inf
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state['data'] != fingerprint:
            raise ValueError('Dataset changed since checkpoint')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        start, steps, best = state['epoch'], state['steps'], state['best']
    print('train',len(train),'validation',len(validation),'epoch',start,'scales',model.scales,flush=True)
    for epoch in range(start,args.epochs):
        order = list(range(len(train)))
        random.Random(6257+epoch).shuffle(order)
        for at in range(0,len(order),32):
            batch = [encode(json.loads(train[i])) for i in order[at:at+32]]
            with torch.no_grad():
                soft = teacher(batch)[0].softmax(1)
                for i,row in enumerate(batch):
                    label = torch.tensor(row['targets'])
                    share = 1.0 if row['source'] in ('syzygy-exact','tablebase','redis') else 0.75
                    soft[i].mul_(1-share)
                    soft[i,:len(label)] += share*label
            scores = model(batch, steps >= 32)
            loss = -(soft*scores.log_softmax(1)).sum(1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            if steps == 32 or steps % 128 == 0:
                model.export(work/'latest.policy')
                print('update',steps,'epoch',epoch+1,'loss',float(loss.detach()),flush=True)
        metrics = evaluate(model,validation)
        model.export(work/'latest.policy')
        if metrics['ce'] < best:
            model.export(work/'best.policy')
            best = metrics['ce']
        state = dict(epoch=epoch+1,steps=steps,best=best,data=fingerprint,
                     model=model.state_dict(),optimizer=optimizer.state_dict())
        tmp = checkpoint.with_suffix('.tmp')
        torch.save(state,tmp)
        tmp.replace(checkpoint)
        print('completed epoch',epoch+1,metrics,flush=True)


if __name__ == '__main__':
    main()
