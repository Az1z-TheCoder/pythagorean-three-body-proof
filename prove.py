#!/usr/bin/env python3
"""
Run the whole computer-assisted proof.

    python3 prove.py [--out results]

1. Validated integration of the Pythagorean orbit from the exact initial data up to T = 64
   (pythagorean.integrate).  It proves that the solution exists and has no collision on [0, 64], and it
   yields a box that contains the state at time T.
2. The hypotheses of the escape lemma (PROOF.md, Lemma 5) are checked for every state of that box
   (pythagorean.escape_check).

Every bound is computed with Python integers only; no third-party package is needed.
The exit status is 0 if and only if every hypothesis was verified.
"""
import json
import math
import os
import sys
import time

import pythagorean as pp

T_FINAL = 64.0
ORDER = 28          # order of the Taylor expansion of the solution
GORDER = 8          # initial order of the Taylor expansion of the derivative of the flow (adapted on the way)
TOL_EXP = -32       # steps are chosen so that the remainder bound stays below 10^TOL_EXP
A_NUM, A_DEN = 29, 25   # the free parameter A = 29/25 of the escape lemma

NAMES = ["r_x", "r_y", "q1_x", "q1_y", "r'_x", "r'_y", "q1'_x", "q1'_y"]
LABEL = [("rho", "rho = |R|"), ("rhodot", "d rho/dt"), ("Rdot", "|R'|"), ("r", "|r|"), ("h", "h = |r'|^2/2 - 9/|r|"),
         ("ell", "ell = r x r'"), ("D0", "D0 = rho - 5A/9"), ("F", "F = rhodot^2/2 - 12/D0"),
         ("vinf", "v_inf = sqrt(2F)"), ("Vmax", "V_max"), ("dh", "delta_h"), ("hmax", "h + delta_h"),
         ("Astar", "A* = 9/|h + delta_h|"), ("dell", "delta_ell")]


def show(b, digits=24):
    return "%s +- %s" % pp.ball_str(b, digits)


def main():
    out = "results"
    if "--out" in sys.argv:
        out = sys.argv[sys.argv.index("--out") + 1]
    os.makedirs(out, exist_ok=True)
    ONE = pp.ONE
    t0 = time.time()
    print("Validated integration of the Pythagorean three-body problem: fixed point with %d fractional bits," % pp.P)
    print("Taylor order %d, remainder tolerance 1e%d.  Progress (boxes at the listed times):" % (ORDER, TOL_EXP), flush=True)
    cps = [float(i) for i in range(1, int(T_FINAL))] + [15.75, 15.875, 59.5]
    t, Z, stats, rec = pp.integrate(T_FINAL, order=ORDER, gorder=GORDER, tol_exp=TOL_EXP, checkpoints=cps, log=sys.stdout)
    assert t == int(T_FINAL) << pp.P
    X = rec[t]
    print()
    print("STEP 1.  The solution exists on [0, %g]: %d validated steps, the smallest of length %.3e." % (
        T_FINAL, stats["steps"], stats["hmin"] / ONE))
    lo = [math.isqrt(s << pp.P) for s in stats["dmin2"]]                 # floor of the root: a lower bound
    hi = [math.isqrt(s << pp.P) + 1 for s in stats["dmin2_upper"]]       # an upper bound of the minimum
    print("  Smallest mutual distances on [0, %g] (lower bound on the whole interval, upper bound from the step ends):" % T_FINAL)
    for name, a, b in zip(["|q2 - q3|", "|q1 - q2|", "|q1 - q3|"], lo, hi):
        print("    %s <= min %s <= %s" % (pp.dec(a, 9), name, pp.dec(b, 9, up=True)))
    print("  Box containing the state at T = %g   (r = q3 - q2):" % T_FINAL)
    for n, b in zip(NAMES, X):
        print("    %-6s = %s" % (n, show(b)))
    en = pp.energy(X)
    assert pp.b_lo(en) * 60 <= -769 * ONE <= pp.b_hi(en) * 60, "the energy enclosure does not contain -769/60"
    print("  consistency: the enclosure of the total energy over this box, %s, contains -769/60 = -12.81666..." % show(en))

    ok, rep, conds = pp.escape_check(X, A_NUM, A_DEN)
    print()
    print("STEP 2.  Escape lemma with A = %d/%d, evaluated on the box at T = %g:" % (A_NUM, A_DEN, T_FINAL))
    for k, text in LABEL:
        if k in rep:
            print("    %-24s = %s" % (text, show(rep[k], 20)))
    for k, v in conds.items():
        print("    hypothesis  %-14s : %s" % (k, "verified" if v else "NOT VERIFIED"))
    print()

    record = {
        "fixed_point_bits": pp.P, "T": T_FINAL, "order": ORDER, "tolerance_exponent": TOL_EXP, "A": "%d/%d" % (A_NUM, A_DEN),
        "steps": stats["steps"],
        "smallest_distances": {n: {"lower": pp.dec(a, 15), "upper": pp.dec(b, 15, up=True)}
                               for n, a, b in zip(["q2q3", "q1q2", "q1q3"], lo, hi)},
        "enclosures": {pp.dec(tt, 6): {n: dict(zip(("centre", "radius"), pp.ball_str(b, 40))) for n, b in zip(NAMES, rec[tt])}
                       for tt in sorted(rec)},
        "escape_lemma": {k: dict(zip(("centre", "radius"), pp.ball_str(v, 30))) for k, v in rep.items()},
        "hypotheses": conds, "verified": bool(ok),
    }
    with open(os.path.join(out, "enclosures.json"), "w") as fh:
        json.dump(record, fh, indent=1)
    # the exact integer data (value = integer / 2^scale_bits), to re-check Step 2 or to compare with another integrator
    with open(os.path.join(out, "boxes_fixed_point.json"), "w") as fh:
        json.dump({"scale_bits": pp.P, "boxes": {str(tt): [[str(b[0]), str(b[1])] for b in rec[tt]] for tt in sorted(rec)}}, fh)

    if ok:
        vinf = pp.b_lo(rep["vinf"])
        ell_lo = min(abs(pp.b_lo(rep["ell"])), abs(pp.b_hi(rep["ell"]))) - pp.b_hi(rep["dell"])     # |ell(t)| >= this
        rmin = (ell_lo * ell_lo) // (18 * ONE)
        hmin_ = pp.b_lo(rep["h"]) - pp.b_hi(rep["dh"])
        print("THEOREM VERIFIED.  The Pythagorean orbit has no collision for t >= 0, and for all t >= %g:" % T_FINAL)
        print("    |q1 - (4 q2 + 5 q3)/9|  >=  %s + %s (t - %g)      (the mass 3 escapes)" % (
            pp.dec(pp.b_lo(rep["rho"]), 6), pp.dec(vinf, 6), T_FINAL))
        print("    %s  <=  |q2 - q3|  <=  %s                    (the masses 4 and 5 stay together)" % (
            pp.dec(rmin, 6), pp.dec(pp.b_hi(rep["Astar"]), 6, up=True)))
        print("    |q1 - q2|, |q1 - q3|  >=  %s + %s (t - %g)" % (pp.dec(pp.b_lo(rep["D0"]), 6), pp.dec(vinf, 6), T_FINAL))
        print("    binary energy per reduced mass  h(t) = |r'|^2/2 - 9/|r|  in  [%s, %s]" % (
            pp.dec(hmin_, 6), pp.dec(pp.b_hi(rep["hmax"]), 6, up=True)))
    else:
        print("NOT VERIFIED: at least one hypothesis failed.")
    print("[%.0f s]" % (time.time() - t0))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
