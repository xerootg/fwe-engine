#!/usr/bin/env python3
"""Writes the synthetic routing trace the bank replay test uses (deterministic, no inputs).

usage: make_synthetic_trace.py OUT

Six layers of 16 experts, 4 used per token. Tokens walk the layers in order, as decode does;
selections are skewed (a few hot experts per layer, drifting over time) so that a small bank
both hits and evicts. Mixed in: decode columns on layers 0 to 3 (kind 1, 8 to 16 ids), prompt batches through
the bank (kind 2) and staged (kind 3), large decode batches on layers 0 to 3 that take the
scan-resistant path (more than 32 tokens of 4 ids) and batches of exactly 128 and 129 ids, an
empty staged batch, two records a restart cut (a cut payload, whose count swallows the next
header as plausible ids and so reads as one record, and a cut header) and a cut header at the
end of the file.
"""
import struct, sys

state = 0x2545F4914F6CDD1D
def rnd(n):
    global state
    state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
    return (state >> 33) % n

NE, NUSED, NL = 16, 4, 6
out = bytearray()
def rec(layer, kind, ids):
    out.extend(struct.pack("<3i", layer, len(ids), kind))
    out.extend(struct.pack("<%di" % len(ids), *ids))

def pick(layer, step, k):
    hot = (layer * 3 + step // 40) % NE
    ids = []
    while len(ids) < k:
        x = (hot + rnd(4)) % NE if rnd(3) else rnd(NE)
        if x not in ids:
            ids.append(x)
    return ids

for step in range(240):
    if step == 60 or step == 170:
        for layer in range(NL):
            rec(layer, 2, [rnd(NE) for _ in range(48)])
    if step == 120:
        for layer in range(NL):
            rec(layer, 3, sorted(set(rnd(NE) for _ in range(12))))
        rec(0, 3, [])
    if step % 50 == 25:
        for layer in range(4):
            rec(layer, 1, [rnd(NE) for _ in range(33 * NUSED)])
    if step % 50 == 40:  # either side of the 32-token boundary: the first promotes, the second scans
        for layer in range(4):
            rec(layer, 1, [rnd(6) for _ in range(32 * NUSED)])
            rec(layer, 1, [rnd(6) for _ in range(32 * NUSED + 1)])
    if step == 90:
        out.extend(struct.pack("<3i", 2, 4, 0) + struct.pack("<2i", 1, 2))  # payload cut short
    if step == 150:
        out.extend(struct.pack("<2i", 4, 4))  # header cut short
    for layer in range(NL):
        if step % 7 == 3 and layer < 4:
            cols = 2 + rnd(3)
            rec(layer, 1, [x for _ in range(cols) for x in pick(layer, step, NUSED)])
        else:
            rec(layer, 0, pick(layer, step, NUSED))
out.extend(struct.pack("<2i", 0, 4))  # a cut header at the end
open(sys.argv[1], "wb").write(out)
