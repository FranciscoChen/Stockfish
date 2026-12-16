#!/usr/bin/env python3
"""Write src/quiet_weights.h from a raw 180 KiB L5 table (184320 signed bytes,
the quiet-l5 trainer's bt4.bin). The five arrays are slices of the raw table."""
import hashlib, sys
from array import array
from pathlib import Path

TABLES = [('MovePhase', 0, 98304), ('TheirKingTo', 98304, 122880), ('RiskFrom', 122880, 147456),
          ('RiskTo', 147456, 172032), ('Transition', 172032, 184320)]

def export(table, header, label):
    raw = Path(table).read_bytes()
    if len(raw) != 184320:
        sys.exit(f'{table}: expected 184320 bytes, got {len(raw)}')
    w = array('b', raw)
    lines = ['// SPDX-License-Identifier: GPL-3.0-or-later',
             f'// {label} L5 {hashlib.sha256(raw).hexdigest()}',
             '#pragma once', '#include "misc.h"', '', 'namespace Stockfish::QuietWeights {']
    for name, start, end in TABLES:
        lines += ['', f'alignas(64) inline constexpr i8 {name}[] = {{']
        lines += ['    ' + ', '.join(map(str, w[i:i + 32])) + ',' for i in range(start, end, 32)]
        lines.append('};')
    lines += ['', '}  // namespace Stockfish::QuietWeights']
    Path(header).write_text('\n'.join(lines) + '\n')

if __name__ == '__main__':
    export(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'src/quiet_weights.h',
           sys.argv[3] if len(sys.argv) > 3 else 'BT4')
