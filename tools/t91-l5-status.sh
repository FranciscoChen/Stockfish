#!/usr/bin/env bash
# Status of the L5 quiet table trained on Lc0 T91 policies (service on web2-DE).
set -eu
if [[ ${1:-} == --watch ]]; then exec watch -n 15 bash "$(realpath "$0")"; fi
ssh -T -o BatchMode=yes -o ConnectTimeout=8 ubuntu@141.95.29.203 'cd ~/chessil-t91 && venv/bin/python -' <<'PY'
from pathlib import Path
import json, subprocess
print('T91 L5 · 180 KiB · warm start 578411831a20 ·', subprocess.getoutput('systemctl --user is-active chessil-t91-l5.service'))
rows = [json.loads(l) for l in Path('history.jsonl').read_text().splitlines()] if Path('history.jsonl').exists() else []
rounds = sorted(Path('.').glob('round-*'), key=lambda p: int(p.name[6:]))
if rounds and (not rows or int(rounds[-1].name[6:]) > rows[-1]['round']):
    print(f'Round {rounds[-1].name[6:]} in progress')
def show(label, r):
    print(f"{label:8} {r['round']:5} {r['positions']:>12,}  {r['sha']}  "
          f"{r['bt4_top1']:6.2%} {r['bt4_CE']:.5f}   {r['t91_top1']:6.2%} {r['t91_CE']:.5f}")
print('         Round    Positions  Table         BT4 top-1/CE        T91 top-1/CE')
for r in rows[-8:]:
    show('', r)
for name in ('bt4', 't91'):
    p = Path(f'best-{name}.json')
    if p.exists():
        show(f'Best {name}', json.loads(p.read_text()))
PY
