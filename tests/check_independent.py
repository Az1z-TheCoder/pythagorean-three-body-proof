#!/usr/bin/env python3
"""
Compare the rigorous enclosures written by prove.py (results/boxes_fixed_point.json) with the independent
80-digit, non-rigorous integration (tests/independent_decimal.py).  If both are right, the independent
solution lies inside every enclosure: its own error is far below the radii of the enclosures.

Run:  python3 tests/independent_decimal.py 64 0.125 > independent.txt        (about 3 minutes)
      python3 tests/check_independent.py results/boxes_fixed_point.json independent.txt
"""
import json
import sys
from fractions import Fraction as Fr

boxes = json.load(open(sys.argv[1]))
ONE = 1 << boxes["scale_bits"]
ind = {}
for line in open(sys.argv[2]):
    if line.startswith("T "):
        f = line.split()
        ind[Fr(f[1])] = [Fr(x) for x in f[2:14]]
n = bad = 0
worst = 0.0
for key in sorted(boxes["boxes"], key=int):
    t = Fr(int(key), ONE)
    if t not in ind:
        continue
    s = ind[t]
    q1, v1, q2, v2, q3, v3 = (s[0], s[1]), (s[2], s[3]), (s[4], s[5]), (s[6], s[7]), (s[8], s[9]), (s[10], s[11])
    mine = [q3[0] - q2[0], q3[1] - q2[1], q1[0], q1[1], v3[0] - v2[0], v3[1] - v2[1], v1[0], v1[1]]
    X = [(int(c), int(r)) for c, r in boxes["boxes"][key]]
    ratios = []
    for b, v in zip(X, mine):
        dev = abs(Fr(b[0], ONE) - v)
        rad = Fr(b[1], ONE)
        bad += dev > rad
        ratios.append(float(dev / rad) if rad else 0.0)
    worst = max(worst, max(ratios))
    n += 1
    if float(t) in (1, 8, 15.75, 15.875, 16, 32, 48, 59.5, 60, 62, 64):
        print("t = %-7s largest radius %.2e   largest |independent - centre| / radius = %.1e" % (
            float(t), max(b[1] for b in X) / ONE, max(ratios)))
print("times compared: %d;  components outside their enclosure: %d;  largest ratio %.1e" % (n, bad, worst))
sys.exit(1 if bad else 0)
