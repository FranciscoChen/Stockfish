#!/usr/bin/env python3
"""Write src/policy_weights.h from a raw policy table (int8, 32 units per logit).

A 227,328-byte table (tools/policy_train.cpp) is written as is. A 184,320-byte
L5 quiet table is padded with zeros for the sixth (move kind) lookup.

usage: export_policy.py TABLE [HEADER] [LABEL]
"""
import hashlib
import sys
from array import array
from pathlib import Path

SIZE, L5 = 227328, 184320


def export(table, header, label):
    raw = Path(table).read_bytes()
    if len(raw) == L5:
        raw += bytes(SIZE - L5)
    if len(raw) != SIZE:
        sys.exit(f'{table}: expected {SIZE} or {L5} bytes, got {len(raw)}')
    w = array('b', raw)
    lines = ['// SPDX-License-Identifier: GPL-3.0-or-later',
             f'// {label} policy table {hashlib.sha256(raw).hexdigest()}',
             '#pragma once', '#include "misc.h"', '', 'namespace Stockfish {', '',
             f'alignas(64) inline constexpr i8 PolicyWeights[{SIZE}] = {{']
    lines += ['    ' + ', '.join(map(str, w[i:i + 32])) + ',' for i in range(0, SIZE, 32)]
    lines += ['};', '', '}  // namespace Stockfish']
    Path(header).write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    export(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'src/policy_weights.h',
           sys.argv[3] if len(sys.argv) > 3 else 'BT4')
