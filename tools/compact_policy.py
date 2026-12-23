#!/usr/bin/env python3
"""Convert a policy table, or a trainer's optimizer state, from the old
227,328-slot layout to the compact layout of src/policy.h.

Lookup 0 keeps only destinations a piece can reach from its square, in 8
phase buckets (each old bucket fills its two halves); lookup 5 keeps only
the move kinds a piece can make (only pawns promote). Every slot a legal move
can index keeps its value, so the priors are unchanged.

usage: compact_policy.py OLD.bin NEW.bin               an int8 table
       compact_policy.py --optimizer OLD NEW [TABLE]   policy_train's state;
           with TABLE (old layout, int8), its weights start from that table
"""
import array
import struct
import sys

OLD = 227328
PHASES = (16, 1, 3)  # buckets of lookups 0, 1 and 3, as POLICY_PHASES in src/policy.h


def targets(piece, s):
    f, r = s % 8, s // 8
    on = lambda f, r: r * 8 + f if 0 <= f < 8 and 0 <= r < 8 else None
    out = set()
    if piece == 0:
        if 1 <= r <= 6:
            out = {t for t in (on(f, r + 1), on(f - 1, r + 1), on(f + 1, r + 1)) if t is not None}
            if r == 1: out.add(s + 16)
        return out
    if piece in (1, 5):
        steps = [(1,2),(2,1),(-1,2),(-2,1),(1,-2),(2,-1),(-1,-2),(-2,-1)] if piece == 1 else \
                [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
        out = {t for a, b in steps if (t := on(f + a, r + b)) is not None}
        if piece == 5 and s == 4: out |= {2, 6}
        return out
    dirs = {2: [(1,1),(1,-1),(-1,1),(-1,-1)], 3: [(1,0),(-1,0),(0,1),(0,-1)]}
    for a, b in dirs.get(piece, []) if piece != 4 else dirs[2] + dirs[3]:
        t = s
        while (t := on(t % 8 + a, t // 8 + b)) is not None:
            out.add(t)
    return out


def old_phase(bucket, buckets):
    """The old 4-phase bucket (pieces // 8) holding every position of a bucket (pieces * buckets // 32)."""
    pieces = -(-bucket * 32 // buckets)  # the bucket's fewest pieces
    assert (pieces + 32 // buckets - 1) // 8 == pieces // 8 or buckets < 4, 'a bucket spans two old phases'
    return pieces // 8


def layout(phases=PHASES):
    """The new size, the lookup offsets and (new slot, old slot) for every slot a move can index.
    Old lookups without phases (1 and 3) fill every bucket alike."""
    p0, p1, p3 = phases
    reach = [[sorted(targets(p, s)) for s in range(64)] for p in range(6)]
    per_phase = sum(len(t) for row in reach for t in row)
    L0 = (p0 * per_phase + 63) // 64 * 64
    L1, L2 = L0, L0 + p1 * 24576
    L3 = L2 + 24576
    L4 = L3 + p3 * 24576
    L5, kinds = L4 + 12288, 14 + 5 * 6
    pairs = []
    for fine in range(p0):
        i = fine * per_phase
        for p in range(6):
            for s in range(64):
                for t in reach[p][s]:
                    pairs.append((i, 64 * (384 * old_phase(fine, p0) + 64 * p + s) + t)); i += 1
    for b in range(p1):
        pairs += [(L1 + 24576 * b + i, 98304 + i) for i in range(24576)]
    pairs += [(L2 + i, 122880 + i) for i in range(24576)]
    for b in range(p3):
        pairs += [(L3 + 24576 * b + i, 147456 + i) for i in range(24576)]
    pairs += [(L4 + i, 172032 + i) for i in range(12288)]
    for ph in range(4):
        for p in range(6):
            for kind in range(14 if p == 0 else 6):
                row = kind if p == 0 else 14 + 6 * (p - 1) + kind
                for c in range(2):
                    a = 184320 + 64 * (2 * (14 * (6 * ph + p) + kind) + c)
                    b = L5 + 64 * (2 * (kinds * ph + row) + c)
                    pairs += [(b + k, a + k) for k in range(64)]
    return L5 + 4 * kinds * 2 * 64, dict(L0=L0, L1=L1, L2=L2, L3=L3, L4=L4, L5=L5), pairs


def remap(old, size, pairs, zero=0):
    new = [zero] * size
    for n, o in pairs:
        new[n] = old[o]
    return new


def convert(old, phases=PHASES):
    assert len(old) == OLD, len(old)
    size, _, pairs = layout(phases)
    return bytes(remap(old, size, pairs))


def convert_optimizer(src, dst, table=None, phases=PHASES):
    raw = open(src, 'rb').read()
    head, body = raw[:24], array.array('d', raw[24:])
    assert len(body) == 3 * OLD, len(body)
    w, acc, sumw = (body[i * OLD:(i + 1) * OLD] for i in range(3))
    if table:
        t = array.array('b', open(table, 'rb').read())
        assert len(t) == OLD
        w = sumw = array.array('d', (v / 32 for v in t))
    size, _, pairs = layout(phases)
    out = array.array('d')
    for a in (w, acc, sumw):
        out.extend(remap(a, size, pairs, 0.0))
    with open(dst, 'wb') as f:
        f.write(head)
        out.tofile(f)
    ntrain, moves, nsnap = struct.unpack('=qqq', head)
    return size, ntrain


if __name__ == '__main__':
    if sys.argv[1].startswith('--phases='):  # e.g. --phases=8,4,1, as POLICY_PHASES
        PHASES = tuple(int(x) for x in sys.argv.pop(1).split('=')[1].split(','))
    if sys.argv[1] == '--optimizer':
        size, ntrain = convert_optimizer(*sys.argv[2:5], phases=PHASES)
        print(f'optimizer for {size} slots, {ntrain} positions trained')
    else:
        out = convert(open(sys.argv[1], 'rb').read(), PHASES)
        open(sys.argv[2], 'wb').write(out)
        print(f'{len(out)} bytes')
