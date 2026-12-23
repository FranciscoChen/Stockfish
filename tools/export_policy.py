#!/usr/bin/env python3
"""Write src/policy_weights.h from a raw policy table (int8, 32 units per logit).

A table in src/policy.h's compact layout (--phases=16,1,3 by default) is written as is. A
227,328-byte table in the old six-lookup layout, or a 184,320-byte L5 quiet
table (padded with zeros for lookup 5), is converted first.

usage: export_policy.py TABLE [HEADER] [LABEL]
"""
import hashlib
import sys
from array import array
from pathlib import Path

import compact_policy
from compact_policy import convert

OLD, L5 = 227328, 184320


def export(table, header, label):
    SIZE = compact_policy.layout(compact_policy.PHASES)[0]
    raw = Path(table).read_bytes()
    if len(raw) == L5:
        raw += bytes(OLD - L5)
    if len(raw) == OLD:
        raw = convert(raw, compact_policy.PHASES)
    if len(raw) != SIZE:
        sys.exit(f'{table}: expected {SIZE}, {OLD} or {L5} bytes, got {len(raw)}')
    w = array('b', raw)
    lines = ['// SPDX-License-Identifier: GPL-3.0-or-later',
             f'// {label} policy table {hashlib.sha256(raw).hexdigest()}',
             '#pragma once', '#include "misc.h"', '', 'namespace Stockfish {', '',
             f'alignas(64) inline constexpr i8 PolicyWeights[{SIZE}] = {{']
    lines += ['    ' + ', '.join(map(str, w[i:i + 32])) + ',' for i in range(0, SIZE, 32)]
    lines += ['};', '', '}  // namespace Stockfish']
    Path(header).write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    if sys.argv[1].startswith('--phases='):  # as POLICY_PHASES in src/policy.h
        compact_policy.PHASES = tuple(int(x) for x in sys.argv.pop(1).split('=')[1].split(','))
    export(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'src/policy_weights.h',
           sys.argv[3] if len(sys.argv) > 3 else 'BT4')
