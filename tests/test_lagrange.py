#!/usr/bin/env python3
"""
Test of the validated integrator on a three-body solution known in closed form: Lagrange's rotating
equilateral triangle (masses 3, 4, 5, side 1, angular velocity sqrt(12)).  The exact solution at time t is
the initial configuration rotated by the angle sqrt(12) t.  The test checks that the rigorous enclosure
contains it.  mpmath is needed, only for the closed-form reference values (pip install mpmath).

Run:  python3 tests/test_lagrange.py        (about 20 seconds)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mpmath as mp
import pythagorean as pp

mp.mp.dps = 90
P, ONE = pp.P, pp.ONE

m = [mp.mpf(3), mp.mpf(4), mp.mpf(5)]
tri = [mp.matrix([0, 0]), mp.matrix([1, 0]), mp.matrix([mp.mpf(1) / 2, mp.sqrt(3) / 2])]
com = (m[0] * tri[0] + m[1] * tri[1] + m[2] * tri[2]) / 12
q = [p - com for p in tri]
w = mp.sqrt(12)                                   # omega^2 = (total mass) / side^3


def rot90(v):
    return mp.matrix([-v[1], v[0]])


def state(t):
    """Exact state (r, q1, r', q1') at time t, r = q3 - q2."""
    c, s = mp.cos(w * t), mp.sin(w * t)
    Q = [mp.matrix([c * v[0] - s * v[1], s * v[0] + c * v[1]]) for v in q]
    r, q1 = Q[2] - Q[1], Q[0]
    return [r[0], r[1], q1[0], q1[1], w * rot90(r)[0], w * rot90(r)[1], w * rot90(q1)[0], w * rot90(q1)[1]]


x0 = state(mp.mpf(0))
c0 = [int(mp.floor(v * mp.mpf(2) ** P)) for v in x0]
for T in (0.5, 1.0, 2.0, 4.0):
    Z = pp.Zonotope(c0)
    Z.levels[0].append([[2 if i == k else 0 for k in range(8)] for i in range(8)])   # the exact data lie within 2 units
    t, Zt, stats, rec = pp.integrate(T, order=28, gorder=8, tol_exp=-32, log=None, state=(0, Z))
    X = rec[t]
    exact = state(mp.mpf(T))
    worst = mp.mpf(0)
    for b, v in zip(X, exact):
        dev = abs(mp.mpf(b[0]) / mp.mpf(2) ** P - v)
        rad = mp.mpf(b[1]) / mp.mpf(2) ** P
        assert dev <= rad, "the exact solution is outside the enclosure"
        worst = max(worst, dev / rad)
    print("T = %.1f (%.2f turns): %d steps, largest radius %.2e, exact solution inside (|deviation| / radius <= %.1e)" % (
        T, float(w * T / (2 * mp.pi)), stats["steps"], max(b[1] for b in X) / ONE, float(worst)))
print("LAGRANGE TEST PASSED")
