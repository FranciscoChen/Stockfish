#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run python3 tools/backup_check.py ENGINE [REFERENCE] with matching networks."""
import re
import subprocess
import sys


def check(engine):
    commands = [
        "setoption name Hash value 16",
        "setoption name PolicyBook value <empty>",
        "setoption name QSearchPlies value 0",
        "position startpos",
        "go nodes 512",
        "go nodes 137",
    ]
    # The last move to settle a position can have a different result from
    # the parent. Include both immediate wins and all-replies draws.
    for fen in [
        "7k/8/6K1/8/8/8/8/R7 w - - 0 1",
        "3k4/8/8/8/4Q3/8/1B2K1B1/R6R w - - 99 60",
        "7k/8/5K2/8/8/8/8/R7 w - - 0 1 moves a1b1 h8h7 b1a1 h7h8 a1b1 h8h7 b1a1",
    ]:
        commands += ["ucinewgame", "position fen " + fen, "go nodes 5000"]

    # Reuse the same tree across thread changes and a full arena. Chessil
    # joins the previous search on go, set_threads and new_game.
    commands += ["ucinewgame", "position startpos"]
    stages = [(1, 160000), (4, 8000), (1, 1024), (2, 1024)]
    for threads, visits in stages:
        commands += [f"setoption name Threads value {threads}", f"go nodes {visits}"]
    commands += ["ucinewgame", "quit"]

    output = subprocess.run([engine], input="\n".join(commands) + "\n", text=True,
                            stdout=subprocess.PIPE, check=True, timeout=90).stdout
    assert "ERROR:" not in output and "hash full:" in output, output
    results = []
    report = None
    for line in output.splitlines():
        if line.startswith("info depth "):
            report = re.fullmatch(r"info depth (\d+) time \d+ nodes (\d+) nps \d+ tbhits \d+ "
                                  r"score (.+?) wdl (\d+) (\d+) (\d+) pv (.+)", line)
        if line.startswith("bestmove "):
            assert report and line.split()[1] == report[7].split()[0], line
            assert sum(map(int, report.group(4, 5, 6))) == 1000, report[0]
            results.append((int(report[2]), report.groups(), line))
            report = None
    assert len(results) == 5 + len(stages), output
    assert [r[0] for r in results[:2]] == [512, 649]
    assert results[2][1][2:6] == ("mate 1", "1000", "0", "0")
    for result in results[3:5]:
        assert result[1][2:6] == ("cp 0", "0", "1000", "0"), result

    # Workers already backing up when the limit is reached can finish.
    previous = 0
    for (threads, visits), (total, _, _) in zip(stages, results[5:]):
        assert visits <= total - previous < visits + threads, (threads, previous, total)
        previous = total
    return results[:6]  # only single-worker searches are reproducible


if __name__ == "__main__":
    actual = check(sys.argv[1])
    if len(sys.argv) > 2:
        expected = check(sys.argv[2])
        assert actual == expected, (actual, expected)
    print("Backup checks passed")
