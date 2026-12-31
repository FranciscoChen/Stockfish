#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare fixed-visit UCI results while switching a worker between Astra and NNUE.

Run python3 tools/input_check.py REFERENCE ENGINE [PAIR...].
Both builds need the same NNUE file. Each optional pair is loaded in turn.
"""
import re
import subprocess
import sys


def run(binary, external):
    commands = ["setoption name Hash value 16", "setoption name PolicyBook value <empty>",
                "setoption name QSearchPlies value 4"]
    positions = [
        "startpos",
        "startpos moves g1f3 b8c6 b1c3 g8f6",
        "fen r3k2r/pp1n1ppp/2b1bn2/q1Pp4/3P4/2N1BN2/PPQ2PPP/R3K2R w KQkq - 12 16",
        "fen 8/8/8/3pP3/8/8/8/k5K1 w - d6 0 30",
        "fen r7/1P6/8/8/8/8/7k/K7 w - - 0 1",
        "fen 8/8/1k6/8/8/8/2K5/5R2 b - - 97 60",
        "fen 8/8/1k6/8/8/8/2K5/5R2 b - - 0 60",
    ]
    modes = ["<embedded>", "<none>"] + external + ["<none>", "<embedded>"]
    for mode in modes:
        commands += ["ucinewgame", "setoption name AstraPair value " + mode]
        for position in positions:
            commands += ["ucinewgame", "position " + position, "go nodes 500"]
    commands += ["ucinewgame", "quit"]
    text = subprocess.run([binary], text=True, input="\n".join(commands) + "\n",
                          capture_output=True, timeout=60, check=True).stdout
    assert "ERROR" not in text, text
    results = []
    report = None
    for line in text.splitlines():
        if line.startswith("info depth "):
            report = re.sub(r" (?:time|nps) \d+", "", line)
        if line.startswith("bestmove "):
            assert report is not None, line
            results.append((report, line))
            report = None
    n = len(positions)
    assert len(results) == n * len(modes), text
    assert results[:n] == results[-n:] and results[n:2*n] == results[-2*n:-n]
    assert results[:n] != results[n:2*n]
    return results


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    expected = run(sys.argv[1], sys.argv[3:])
    actual = run(sys.argv[2], sys.argv[3:])
    assert actual == expected, [(x,y) for x,y in zip(expected,actual) if x != y]
    print(f"{len(actual)} searches matched across evaluator switches")
