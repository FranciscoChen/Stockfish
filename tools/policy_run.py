#!/usr/bin/env python3
"""Continuous training of chessil's all-moves policy table on BT4 Test80 labels.

quiet-l5/run.py with the chessil trainer: same Test80 blocks, holdout,
exclusions and shuffle, rounds of 32 blocks. Warm start: an L5 quiet table
(seed.bin, 180 KiB) with the move-kind lookup at zero.
Run from a directory holding policy_train and seed.bin.
"""
import array, hashlib, json, random, shutil, sqlite3, struct, subprocess, zlib, gzip
from datetime import datetime, timezone
from pathlib import Path

SIZE, L5 = 227328, 184320
root = Path.cwd()
home = Path.home()


def now(): return datetime.now(timezone.utc).isoformat(timespec='seconds')
def key(fen): return ' '.join(fen.split()[:4])
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    tmp = Path(str(path) + '.new')
    tmp.write_text(json.dumps(data) + '\n')
    tmp.replace(path)


def link(name, dest):
    tmp = Path(name + '.tmp')
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(dest)
    tmp.replace(name)


def metrics(path):
    words = (path / 'log').read_text().splitlines()[-1].split()
    info = {k: float(v) if k in ('top1', 'top3', 'CE', 'uniform', 'qCE') else int(v)
            for k, v in zip(words[::2], words[1::2])}
    assert (path / 'table.bin').stat().st_size == SIZE
    info['sha'] = digest(path / 'table.bin')[:12]
    return info


db = sqlite3.connect('file:' + str(home / '.local/share/v6-bt4-label/archive/test80.sqlite') + '?mode=ro', uri=True)
ids = [i for i, in db.execute('select first from batches order by first')]
assert len(ids) == 2508 and ids[-1] + 8191 == 20879682


def block(i):
    payload, = db.execute('select payload from batches where first=?', (i,)).fetchone()
    rows = json.loads(zlib.decompress(payload))
    assert len(rows) == 8192 and rows[0][0] == i and rows[-1][0] == i + 8191
    return rows


chosen = [ids[i * len(ids) // 136] for i in range(136)]
hold = chosen[::17]
todo = sorted(set(ids) - set(chosen))
random.Random(256).shuffle(todo)
exclude = set()
for name in ['validation.json', 'tablebase-validation.json']:
    for row in json.load(open(home / 'v6-policy/bt4-wide-1024' / name)):
        exclude.add(key(row['fen']))
with gzip.open(home / 'v6-policy/bt4-wide-1024/local.jsonl.gz', 'rt') as f:
    for part in json.loads(next(f))['reserved']:
        for row in part:
            exclude.add(key(row['fen']))
valid = []
for i in hold:
    for row in block(i):
        exclude.add(key(row[1]))
        if row[4]:
            valid.append(row[4])


def train(path, optimizer, batch):
    path.mkdir(exist_ok=True)
    with (path / 'log').open('w') as log, subprocess.Popen(
            [str(root / 'policy_train'), str(optimizer.absolute())], cwd=path, stdin=subprocess.PIPE,
            stderr=log, text=True) as proc:
        for index, i in enumerate(batch):
            for row in block(i):
                if row[4] and key(row[1]) not in exclude:
                    proc.stdin.write('T ' + row[4] + '\n')
            save(root / 'activity.json', dict(at=now(), blocks=index + 1, total=len(batch)))
        for label in valid:
            proc.stdin.write('V ' + label + '\n')
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('training failed, inspect ' + str(path / 'log'))
    return metrics(path)


if not (root / 'current').exists():
    path = root / 'seed'
    weights = array.array('d', (v / 32 for v in array.array('b', (root / 'seed.bin').read_bytes())))
    assert len(weights) == L5
    weights.extend([0.0] * (SIZE - L5))
    with open(root / 'initial', 'wb') as f:
        f.write(struct.pack('=qqq', 0, 0, 0))
        weights.tofile(f)
        f.write(bytes(len(weights) * 8))
        weights.tofile(f)
    seed = train(path, root / 'initial', [])
    assert (path / 'table.bin').read_bytes() == (root / 'seed.bin').read_bytes() + bytes(SIZE - L5)
    save(path / 'state.json', dict(round=0, epoch=1, blocks=0, total=len(todo), at=now(), **seed))
    link('current', 'seed')
(root / 'champions').mkdir(exist_ok=True)
while True:
    state = json.loads((root / 'current/state.json').read_text())
    best = root / 'best.json'
    if not best.exists() or state['CE'] < json.loads(best.read_text())['CE']:
        dest = 'champions/' + state['sha'] + '.bin'
        shutil.copyfile(root / 'current/table.bin', root / dest)
        save(root / (dest + '.json'), state)
        link('best.bin', dest)
        save(best, state)
    print(json.dumps(state), flush=True)
    epoch, offset = state['epoch'], state['blocks']
    if offset == len(todo):
        epoch, offset = epoch + 1, 0
    order = todo.copy()
    random.Random(5000 + epoch).shuffle(order)
    batch = order[offset:offset + 32]
    path = root / ('slot' + str((state['round'] + 1) % 2))
    result = train(path, root / 'current/optimizer', batch)
    assert result['train'] > state['train']
    new = dict(round=state['round'] + 1, epoch=epoch, blocks=offset + len(batch), total=len(todo), at=now(), **result)
    save(path / 'state.json', new)
    link('current', path.name)
    with open(root / 'history.jsonl', 'a') as f:
        print(json.dumps(new), file=f)
