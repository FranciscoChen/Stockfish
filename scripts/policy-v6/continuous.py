"""Stream fresh LC0 positions, distill V5, and screen quantized V6 candidates."""
import argparse
from collections import Counter
import fcntl
import gzip
import hashlib
import io
import json
from pathlib import Path
import random
import shutil
import sqlite3
import struct
import tarfile
import time
import urllib.request

import chess
import chess.polyglot
import chess.syzygy
import numpy as np
import torch

from train import TEACHER, IncrementalPolicy, Policy, encode
from lc0_training_data import candidates
from newnetwork_data import BOOK, TABLES, book_policy, decode, exact_local, key
from newnetwork_cleaning import opening_q_gate, rejection
from newnetwork_policy_cleanup import clean_policy

BATCH = 1024


def load_export(model, payload):
    magic, si, so = struct.unpack_from('<8sII', payload)
    if magic != b'SFPOLI6\0' or [si, so] != model.scales:
        raise ValueError('Unexpected V6 layout or scales')
    at = 16
    with torch.no_grad():
        for parameter, scale, dtype in [(model.input.weight,si,'i1'), (model.bias,si,'<i2'),
                (model.output.weight,so,'i1'), (model.phase,1024,'<i2')]:
            data = np.frombuffer(payload, dtype=dtype, count=parameter.numel(), offset=at)
            parameter.copy_(torch.tensor(data.copy()).reshape_as(parameter) / scale)
            at += data.nbytes
    if at != len(payload):
        raise ValueError('Unexpected trailing weights')


def score(model, validation):
    totals = np.zeros((4, 4))
    with torch.no_grad():
        for i in range(0, len(validation), 32):
            rows = validation[i:i+32]
            for logits, row in zip(model(rows, True), rows):
                target = torch.tensor(row['targets'])
                scores = logits[:len(target)]
                best = target.max()
                top = target[scores.topk(min(3,len(scores))).indices]
                totals[row['_v5_bucket']] += (1, -float(target @ scores.log_softmax(0)),
                                               int(top[0] == best), int(top.max() == best))
    def summarize(x):
        n, ce, one, three = x
        return dict(n=int(n), ce=ce/n, top1=one/n, top3=three/n) if n else dict(n=0)
    return dict(summarize(totals.sum(axis=0)), buckets=list(map(summarize,totals)))


def promotes(candidate, incumbent):
    return (candidate['ce'] <= incumbent['ce'] - .002
            and candidate['top1'] >= incumbent['top1'] - .002
            and candidate['top3'] >= incumbent['top3'] - .002
            and all(a['n'] < 100 or a['ce'] <= b['ce'] + .05
                    for a,b in zip(candidate['buckets'],incumbent['buckets'])))


def archive_games(url, offset, stats, book, tables):
    req = urllib.request.Request(url, headers={'User-Agent':'curl/8.5.0'})
    with urllib.request.urlopen(req,timeout=90) as stream, tarfile.open(fileobj=stream,mode='r|*') as tar:
        for index,member in enumerate(tar):
            if index < offset or not member.isfile() or not member.name.endswith('.gz'):
                continue
            if member.size > 16 << 20:
                stats['oversize'] += 1
                continue
            compressed = tar.extractfile(member).read()
            try:
                with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as f:
                    raw = f.read((16<<20)+1)
            except (EOFError,OSError):
                stats['bad_gzip'] += 1
                continue
            size = {6:8356,7:8396}.get(int.from_bytes(raw[:4],'little'))
            if not size or len(raw) % size or len(raw) > 16 << 20:
                stats['bad_record'] += 1
                continue
            game = hashlib.sha256(raw).hexdigest()
            if int(game[:8],16)%20 == 0 or opening_q_gate(raw)[0]:
                continue
            # Read actual consecutive records for the next-ply blunder check.
            records = decode(raw)
            plies = list(range(16,len(records)-1))
            random.Random(game).shuffle(plies)
            rows = []
            for ply in plies:
                row = records[ply]
                if not row:
                    continue
                row['record'] = ply
                board = chess.Board(row['fen'])
                if chess.popcount(board.occupied)<=8 or not board.is_valid() or rejection(row,records[ply+1]):
                    continue
                row.update(source='leela')
                try:
                    ready = encode(clean_policy(row))
                except (ValueError, KeyError):
                    stats['bad_target'] += 1
                    continue
                rows.append((key(board),ready))
                if len(rows)==12:
                    break
            # Add at most one trusted opening and one game-reached exact ending.
            # Never substitute a noisy played move for an unavailable label.
            for opening in (True,False):
                indices = list(range(min(16,len(records)))) if opening else plies
                if opening:
                    random.Random(game + ':book').shuffle(indices)
                for i in indices:
                    record = records[i]
                    if not record:
                        continue
                    board = chess.Board(record['fen'])
                    if not board.is_valid():
                        continue
                    if opening:
                        label = book_policy(board,book)
                        if not label:
                            continue
                        source = 'book'
                    else:
                        if not 3 <= chess.popcount(board.occupied) <= 7 or board.can_claim_fifty_moves():
                            continue
                        try:
                            label = {'moves':exact_local(board,tables)}
                        except (KeyError,ValueError):
                            continue
                        source = 'tablebase'
                    try:
                        ready = encode(dict(fen=record['fen'],source=source,**label))
                    except (ValueError,KeyError):
                        continue
                    rows.append((key(board),ready))
                    break
            yield index+1,rows


def atomic(path, data):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)


def run(args):
    work = args.work
    work.mkdir(parents=True,exist_ok=True)
    lock = (work/'train.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1)
    if hashlib.sha256(args.teacher.read_bytes()).hexdigest()!=TEACHER:
        raise ValueError('Teacher mismatch')
    teacher = IncrementalPolicy.read(args.teacher).eval().requires_grad_(False)
    model = Policy(teacher)
    optimizer = torch.optim.Adam([dict(params=model.input.parameters(),lr=.00003),
                                  dict(params=[model.bias,model.output.weight,model.phase],lr=.00016)])
    db = sqlite3.connect(work/'training.sqlite')
    db.executescript("""
      CREATE TABLE IF NOT EXISTS seen(k BLOB PRIMARY KEY) WITHOUT ROWID;
      CREATE TABLE IF NOT EXISTS archive(url TEXT PRIMARY KEY, member INTEGER, done INTEGER);
      CREATE TABLE IF NOT EXISTS state(id INTEGER PRIMARY KEY, step INTEGER, model BLOB, identity TEXT);
      CREATE TABLE IF NOT EXISTS screens(step INTEGER PRIMARY KEY, fresh INTEGER, metrics TEXT, promoted INTEGER);
      CREATE TABLE IF NOT EXISTS champions(step INTEGER PRIMARY KEY, sha TEXT, metrics TEXT, weights BLOB);
    """)
    raw = []
    for name in ('validation.json','tablebase-validation.json'):
        raw += json.loads((args.holdout/name).read_text())
    identity = hashlib.sha256(json.dumps(raw,sort_keys=True).encode()).hexdigest()
    validation = [encode(r) for r in raw]
    state = db.execute('SELECT step,model,identity FROM state WHERE id=1').fetchone()
    if state:
        step, saved, expected = state
        if expected != identity:
            raise ValueError('Holdout changed')
        snapshot = torch.load(io.BytesIO(saved),weights_only=True,map_location='cpu')
        model.load_state_dict(snapshot['model'])
        optimizer.load_state_dict(snapshot['optimizer'])
    else:
        step = 0
        payload = args.seed.read_bytes()
        load_export(model,payload)
        metrics = score(model,validation)
        pilot = sqlite3.connect(args.pilot_db.resolve().as_uri()+'?mode=ro',uri=True)
        with db:
            # Exclude every held-out FEN and the pilot exposures from the stream.
            db.executemany('INSERT OR IGNORE INTO seen VALUES(?)',
                           ((bytes.fromhex(key(chess.Board(r['fen']))),) for r in raw))
            db.executemany('INSERT OR IGNORE INTO seen VALUES(?)',
                           ((bytes.fromhex(k),) for k, in pilot.execute(
                               "SELECT key FROM positions WHERE split='validation' OR (split='train' AND status='ready')")))
            db.execute('INSERT OR REPLACE INTO champions VALUES(0,?,?,?)',
                       (hashlib.sha256(payload).hexdigest(),json.dumps(metrics),payload))
        pilot.close()
    def publish():
        sha,metrics,payload = db.execute('SELECT sha,metrics,weights FROM champions ORDER BY step DESC LIMIT 1').fetchone()
        atomic(work/'champion.policy',payload)
        atomic(work/'champion.json',json.dumps(dict(sha256=sha,**json.loads(metrics)),indent=2).encode())
        return json.loads(metrics)
    book = chess.polyglot.open_reader(str(BOOK))
    tables = chess.syzygy.open_tablebase(str(TABLES),max_fds=16)
    incumbent = publish()
    print('resumed',step,'incumbent',incumbent,flush=True)
    while True:
        if shutil.disk_usage(work).free < 1024**3:
            print('Waiting for disk space',flush=True)
            time.sleep(300)
            continue
        finished = {url for url, in db.execute('SELECT url FROM archive WHERE done=1')}
        pending = db.execute('SELECT url,member FROM archive WHERE done=0 LIMIT 1').fetchone()
        if not pending:
            url = next((u for u,_ in candidates() if u not in finished),None)
            if url is None:
                time.sleep(300)
                continue
            pending = url,0
        url,offset = pending
        print('reading',url,'member',offset,flush=True)
        stats = Counter()
        batch = {}
        def commit_batch(cursor, done):
            nonlocal step,incumbent
            if not batch:
                with db:
                    db.execute('INSERT OR REPLACE INTO archive VALUES(?,?,?)',(url,cursor,done))
                return
            rows = list(batch.values())
            random.Random(6257+step).shuffle(rows)
            for i in range(0,len(rows),32):
                chunk = rows[i:i+32]
                with torch.no_grad():
                    targets = teacher(chunk)[0].softmax(1)
                    for j,r in enumerate(chunk):
                        labels = torch.tensor(r['targets'])
                        share = 1.0 if r['source']=='tablebase' else .75
                        targets[j].mul_(1-share)
                        targets[j,:len(labels)] += share*labels
                loss = -(targets*model(chunk,True).log_softmax(1)).sum(1).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
                optimizer.step()
            step += 1
            latest = work/'latest.policy'
            model.export(latest)
            metrics = score(model,validation)
            promoted = bool(promotes(metrics,incumbent))
            saved = io.BytesIO()
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict()),saved)
            with db:
                db.executemany('INSERT INTO seen VALUES(?)',((k,) for k in batch))
                db.execute('INSERT OR REPLACE INTO state VALUES(1,?,?,?)',(step,saved.getvalue(),identity))
                db.execute('INSERT OR REPLACE INTO archive VALUES(?,?,?)',(url,cursor,done))
                db.execute('INSERT INTO screens VALUES(?,?,?,?)',(step,len(rows),json.dumps(metrics),promoted))
                if promoted:
                    data = latest.read_bytes()
                    db.execute('INSERT INTO champions VALUES(?,?,?,?)',(step,hashlib.sha256(data).hexdigest(),json.dumps(metrics),data))
                    db.execute('DELETE FROM champions WHERE step<>0 AND step NOT IN (SELECT step FROM champions ORDER BY step DESC LIMIT 8)')
            if promoted:
                incumbent = publish()
            print(json.dumps(dict(batch=step,fresh=len(rows),sources=dict(Counter(r['source'] for r in rows)),
                                  promoted=promoted,**metrics)),flush=True)
            batch.clear()
        cursor = offset
        for cursor, group in archive_games(url,offset,stats,book,tables):
            for digest,row in group:
                k = bytes.fromhex(digest)
                if k not in batch and not db.execute('SELECT 1 FROM seen WHERE k=?',(k,)).fetchone():
                    batch[k] = row
            if len(batch)>=BATCH:
                commit_batch(cursor,False)
        commit_batch(cursor,True)
        print('finished',url,dict(stats),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('work','holdout','pilot-db','teacher','seed'):
        parser.add_argument('--'+name,type=Path,required=True)
    run(parser.parse_args())
