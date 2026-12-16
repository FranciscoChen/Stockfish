#!/usr/bin/env python3
"""Continuous L5 quiet-table training on Lc0 T91 self-play policies.

Runs in a work directory holding: train (the quiet-l5 trainer), venv/, tools/
(lgs.py, lc0rec.py, lc0_policy_moves.txt, t91_to_l5.py), manifest.jsonl and
initial-champion (warm start). Each round downloads ROUND_SHARDS shards,
verifies them, streams them through the converter into the trainer, then scores
the table on two fixed validation sets:

  bt4  the quiet-l5 BT4 holdout (62,767 positions from test80.sqlite), the set
       the current champion was selected on; skipped when that database is
       not on this host;
  t91  60,000 positions from the two newest T91 shards, never trained on.

Results go to history.jsonl; best-bt4.bin and best-t91.bin track the winners.
"""
import hashlib, json, random, shutil, sqlite3, subprocess, sys, time, urllib.request, zlib
from pathlib import Path

ROUND_SHARDS = 10
SETS = []
BASE = 'https://huggingface.co/datasets/xushawn/t91-lgs/resolve/main/'
TEST80 = Path.home() / '.local/share/v6-bt4-label/archive/test80.sqlite'
root = Path.cwd()
py = str(root / 'venv/bin/python')


def key(fen):
    return ' '.join(fen.split()[:4])


def save(path, data):
    tmp = Path(str(path) + '.new')
    tmp.write_text(json.dumps(data) + '\n')
    tmp.replace(path)


def download(shard, sha):
    dest = root / 'shards' / Path(shard).name
    for attempt in range(5):
        try:
            urllib.request.urlretrieve(BASE + shard, dest)
            if hashlib.sha256(dest.read_bytes()).hexdigest() == sha:
                return dest
        except OSError as e:
            print('download failed', shard, e, flush=True)
        time.sleep(30 * (attempt + 1))
    raise RuntimeError('cannot download ' + shard)


def metrics(log):
    words = log.read_text().splitlines()[-1].split()
    return {k: float(v) for k, v in zip(words[::2], words[1::2])}


def run_train(directory, optimizer, feed):
    """Runs the trainer in directory; feed(stdin) writes the T and V lines."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'log').open('w') as log, subprocess.Popen(
            [str(root / 'train'), str(optimizer)], cwd=directory, stdin=subprocess.PIPE,
            stderr=log, text=True) as proc:
        feed(proc.stdin)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('trainer failed: ' + str(directory / 'log'))
    return metrics(directory / 'log')


def validation_sets(candidates):
    """Builds valid-bt4.txt, valid-t91.txt and exclude.txt once."""
    if (root / 'exclude.txt').exists():
        return
    # quiet-l5/run.py's holdout: every 17th of 136 evenly spaced 8192-row batches.
    keys, lines, hold = set(), [], []
    if TEST80.exists():
        db = sqlite3.connect('file:' + str(TEST80) + '?mode=ro', uri=True)
        ids = [i for i, in db.execute('select first from batches order by first')]
        if len(ids) == 2508 and ids[-1] + 8191 == 20879682:
            hold = [ids[i * len(ids) // 136] for i in range(136)][::17]
    for i in hold:
        payload, = db.execute('select payload from batches where first=?', (i,)).fetchone()
        for row in json.loads(zlib.decompress(payload)):
            keys.add(key(row[1]))
            if row[4]:
                lines.append('V ' + row[4] + '\n')
    if lines:
        (root / 'valid-bt4.txt').write_text(''.join(lines))

    held = [download(s, sha) for s, _, sha in candidates[-2:]]
    with (root / 'valid-t91.txt').open('w') as f:
        subprocess.run([py, 'tools/t91_to_l5.py', 'V', '--limit', '60000', *map(str, held)],
                       stdout=f, check=True)
    for line in (root / 'valid-t91.txt').read_text().splitlines():
        keys.add(key(json.loads(line[2:])['fen']))
    for p in held:
        p.unlink()
    (root / 'exclude.txt').write_text('\n'.join(sorted(keys)) + '\n')


def evaluate(directory, optimizer):
    """Scores the optimizer's averaged table on both validation sets."""
    result = {}
    for name in SETS:
        lines = (root / f'valid-{name}.txt').read_text()
        m = run_train(directory / f'eval-{name}', optimizer, lambda f: f.write(lines))
        result.update({f'{name}_{k}': m[k] for k in ('validation', 'top1', 'top3', 'CE', 'uniform')})
    return result


def main():
    (root / 'shards').mkdir(exist_ok=True)
    candidates = []
    for line in (root / 'manifest.jsonl').read_text().splitlines():
        r = json.loads(line)
        if r.get('shard') and r['source_tar'].split('-')[3][:6] in ('202607', '202608', '202610'):
            candidates.append((r['shard'], r['positions'], r['shard_sha256']))
    candidates.sort()
    validation_sets(candidates)
    global SETS
    SETS = [n for n in ('bt4', 't91') if (root / f'valid-{n}.txt').exists()]
    order = candidates[:-2]
    random.Random(91).shuffle(order)

    history = root / 'history.jsonl'
    done = [json.loads(l) for l in history.read_text().splitlines()] if history.exists() else []
    if not done:
        scores = evaluate(root / 'round-0', root / 'initial-champion')
        table = (root / f'round-0/eval-{SETS[0]}/bt4.bin').read_bytes()
        base = dict(round=0, shards=0, positions=0, optimizer='initial-champion',
                    sha=hashlib.sha256(table).hexdigest()[:12], **scores)
        with history.open('a') as f:
            print(json.dumps(base), file=f)
        done = [base]
        print(json.dumps(base), flush=True)

    while True:
        last = done[-1]
        start = last['shards']
        if start >= len(order):
            print('all shards used', flush=True)
            return
        chunk = order[start:start + ROUND_SHARDS]
        n = last['round'] + 1
        directory = root / f'round-{n}'
        paths = [download(s, sha) for s, _, sha in chunk]
        validation = (root / f'valid-{SETS[0]}.txt').read_text()

        def feed(stdin):
            conv = subprocess.Popen([py, 'tools/t91_to_l5.py', 'T', '--exclude', 'exclude.txt',
                                     *map(str, paths)], stdout=stdin, stderr=subprocess.PIPE, text=True)
            _, err = conv.communicate()
            if conv.returncode:
                raise RuntimeError('converter failed: ' + err)
            (directory / 'converter.log').write_text(err)
            stdin.write(validation)

        directory.mkdir(exist_ok=True)
        trained = run_train(directory, root / last['optimizer'], feed)
        for p in paths:
            p.unlink()
        row = dict(round=n, shards=start + len(chunk), positions=int(trained['train']),
                   optimizer=f'round-{n}/optimizer',
                   sha=hashlib.sha256((directory / 'bt4.bin').read_bytes()).hexdigest()[:12],
                   at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                   **evaluate(directory, directory / 'optimizer'))
        with history.open('a') as f:
            print(json.dumps(row), file=f)
        done.append(row)
        print(json.dumps(row), flush=True)
        for name in SETS:
            if row[f'{name}_CE'] <= min(r[f'{name}_CE'] for r in done):
                shutil.copyfile(directory / 'bt4.bin', root / f'best-{name}.bin')
                save(root / f'best-{name}.json', row)
        # Keep the optimizer chain short: older rounds' state is no longer needed.
        for old in done[:-2]:
            opt = root / old['optimizer']
            if old['round'] and opt.exists():
                opt.unlink()


if __name__ == '__main__':
    sys.exit(main())
