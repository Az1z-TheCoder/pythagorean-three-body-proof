#!/usr/bin/env python3
"""
A second validated integration with different numerical parameters (320-bit fixed point, Taylor order 22,
tolerance 1e-26, zonotope blocks merged four at a time), compared with the enclosures of the main run
(results/boxes_fixed_point.json).  Two valid enclosures of the same orbit must intersect at every time.

Run:  python3 tests/second_run.py results/boxes_fixed_point.json        (about 8 minutes)
"""
import json
import os
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pythagorean as pp

main = json.load(open(sys.argv[1]))
ONE_MAIN = 1 << main["scale_bits"]
pp.P = 320
pp.ONE = 1 << pp.P
pp.TWO2P = 1 << (2 * pp.P)
pp.Zonotope.BLOCKS = 4
cps = [float(i) for i in range(1, 64)] + [15.75, 15.875, 59.5]
t, Z, stats, rec = pp.integrate(64.0, order=22, gorder=8, tol_exp=-26, checkpoints=cps)
n = bad = 0
for tt, X in rec.items():
    key = str(int(Fr(tt, pp.ONE) * ONE_MAIN))
    if key not in main["boxes"]:
        continue
    for (c1, r1), (c2, r2) in zip(X, main["boxes"][key]):
        lo1, hi1 = Fr(c1 - r1, pp.ONE), Fr(c1 + r1, pp.ONE)
        lo2, hi2 = Fr(int(c2) - int(r2), ONE_MAIN), Fr(int(c2) + int(r2), ONE_MAIN)
        n += 1
        bad += max(lo1, lo2) > min(hi1, hi2)
ok, rep, conds = pp.escape_check(rec[t])
print("second run: %d steps; %d component enclosures compared with the main run, %d disjoint" % (stats["steps"], n, bad))
print("escape lemma on the second run's box at T = 64:", "verified" if ok else "NOT verified", conds)
sys.exit(0 if ok and not bad else 1)
