#!/usr/bin/env bash
# Status of chessil's all-moves policy table training (BT4 Test80, 54.38.53.123).
set -eu
if [[ ${1:-} == --watch ]]; then exec watch -n 15 bash "$(realpath "$0")"; fi
ssh -T -o BatchMode=yes -o ConnectTimeout=8 ubuntu@54.38.53.123 'cd ~/chessil-policy && python3 -' <<'PY'
from pathlib import Path
import json, subprocess
print('chessil policy · 222 KiB · 6 lookups · all moves ·', subprocess.getoutput('systemctl --user is-active chessil-policy.service'))
row = lambda p: json.loads(Path(p).read_text())
def show(label, r):
    print(f"{label:8} {r['round']:5} {r['epoch']:3} {r['train']:>12,}  {r['sha']}  "
          f"{r['top1']:6.2%} {r['top3']:6.2%} {r['CE']:.5f}   {r['qCE']:.5f}")
print('         Round Ep    Positions  Table          Top-1  Top-3      CE   quiet CE')
show('Seed', row('seed/state.json'))
show('Current', row('current/state.json'))
show('Best', row('best.json'))
PY
