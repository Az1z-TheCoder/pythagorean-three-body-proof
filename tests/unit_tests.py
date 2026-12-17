#!/usr/bin/env python3
"""
Unit tests of the building blocks of pythagorean.py.

  * ball arithmetic: every operation is compared with exact rational arithmetic (fractions.Fraction);
  * products of series of balls, compared with exact rational arithmetic;
  * the derivative series, compared with central differences of the value series;
  * inclusion: the coefficients at random points of a box lie in the balls computed for the box.

Run:  python3 tests/unit_tests.py        (about half a minute)
"""
import os
import random
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pythagorean as pp

P, ONE = pp.P, pp.ONE
random.seed(12345)


def rnd_ball(scale_bits=None, rad_bits=None):
    sb = random.choice([-200, -60, -10, 0, 5, 40]) if scale_bits is None else scale_bits
    c = random.randint(-(1 << (P + sb)), 1 << (P + sb))
    rb = random.choice([0, 1, 30, P - 100, P - 20, P + sb - 3]) if rad_bits is None else rad_bits
    r = random.randint(0, 1 << max(rb, 0)) if rb > 0 else 0
    return (c, r)


def sample(b):
    """Exact rational points of the ball: both ends, the centre and a few random points."""
    c, r = b
    pts = [Fr(c - r, ONE), Fr(c, ONE), Fr(c + r, ONE)]
    if r:
        pts += [Fr(c, ONE) + Fr(random.randint(-10 ** 6, 10 ** 6), 10 ** 6) * Fr(r, ONE) for _ in range(3)]
    return pts


def inside(b, v):
    return Fr(b[0] - b[1], ONE) <= v <= Fr(b[0] + b[1], ONE)


# ---- ball arithmetic ------------------------------------------------------------------
n = 0
for _ in range(4000):
    x, y = rnd_ball(), rnd_ball()
    for a in sample(x):
        for b in sample(y):
            assert inside(pp.b_add(x, y), a + b)
            assert inside(pp.b_sub(x, y), a - b)
            assert inside(pp.b_mul(x, y), a * b)
            n += 3
    k = random.randint(1, 50)
    for a in sample(x):
        assert inside(pp.b_div_int(x, k), a / k)
        assert inside(pp.b_scale(x, -k), -k * a)
        assert inside(pp.b_neg(x), -a)
        assert inside(pp.b_hull0(x), a * Fr(random.randint(0, 1000), 1000))
        n += 4
    if pp.b_lo(x) > 0:
        inv = pp.b_inv(x)
        sq = pp.b_sqrt(x)
        lo, hi = Fr(pp.b_lo(sq), ONE), Fr(pp.b_hi(sq), ONE)
        for a in sample(x):
            assert inside(inv, 1 / a)
            assert lo >= 0 and lo * lo <= a <= hi * hi           # sqrt(a) lies in [lo, hi]
            n += 2
print("ball arithmetic: %d containment checks passed" % n)


# ---- products of series ---------------------------------------------------------------
def mk_series(length):
    s = pp.Ser()
    for _ in range(length):
        s.push(rnd_ball(random.choice([-30, 0, 20]), random.choice([0, 5, P - 40])))
    return s


n = 0
for _ in range(300):
    A, B = mk_series(9), mk_series(9)
    for k in range(9):
        got = pp.shift(pp.conv_raw(A, B, k))
        got1 = pp.shift(pp.conv1_raw(A, B, k)) if k >= 1 else None
        for _trial in range(3):
            pa = [random.choice(sample(A.get(i))) for i in range(9)]
            pb = [random.choice(sample(B.get(i))) for i in range(9)]
            assert inside(got, sum(pa[i] * pb[k - i] for i in range(k + 1)))
            n += 1
            if k >= 1:
                assert inside(got1, sum(pa[j] * pb[k - j] for j in range(1, k + 1)))
                n += 1
print("products of series: %d containment checks passed" % n)

# ---- the derivative series against central differences of the value series ---------------
x0 = [pp.b_int(3), pp.b_int(0), pp.b_int(1), pp.b_int(3), (ONE // 7, 0), (-ONE // 3, 0), (ONE // 5, 0), (ONE // 9, 0)]
h = ONE >> 4
K = 10
S, G, _ = pp.taylor(x0, h, K, K)
eps_bits = 90
worst = 0.0
for j in range(8):
    xp = list(x0)
    xm = list(x0)
    xp[j] = (x0[j][0] + (ONE >> eps_bits), 0)
    xm[j] = (x0[j][0] - (ONE >> eps_bits), 0)
    Sp, _, _ = pp.taylor(xp, h, K)
    Sm, _, _ = pp.taylor(xm, h, K)
    for i in range(8):
        for k in range(K + 1):
            fd = Fr(Sp[i].c[k] - Sm[i].c[k], 2 * (ONE >> eps_bits))
            g = Fr(G[i][j].c[k], ONE)
            err = abs(fd - g)
            worst = max(worst, float(err / max(abs(g), Fr(1, 10 ** 12))))
            assert err <= Fr(1, 10 ** 40) + abs(g) * Fr(1, 10 ** 40), (i, j, k, float(fd), float(g))
print("derivative series vs central differences (step 2^-%d): largest relative deviation %.1e" % (eps_bits, worst))

# ---- inclusion over a box ---------------------------------------------------------------
box = [(x0[i][0], ONE >> 12) for i in range(8)]
SB, GB, _ = pp.taylor(box, h, K, K)
n = 0
for _ in range(40):
    pt = [(x0[i][0] + random.randint(-(ONE >> 12), ONE >> 12), 0) for i in range(8)]
    Sp, Gp, _ = pp.taylor(pt, h, K, K)
    for i in range(8):
        for k in range(K + 1):
            assert pp.b_contains(SB[i].get(k), Sp[i].get(k))
            n += 1
            for j in range(8):
                assert pp.b_contains(GB[i][j].get(k), Gp[i][j].get(k))
                n += 1
print("inclusion over a box: %d checks passed" % n)

# ---- merging of generators: random points of the zonotope lie in the merged zonotope ---------
n = 0
for _ in range(60):
    gens = [[random.randint(-(ONE >> random.choice([20, 60, 100])), ONE >> random.choice([20, 60, 100])) for _ in range(8)]
            for _ in range(random.choice([8, 24, 64]))]
    Gm, slack = pp.merge_generators(gens)
    # solve  sum_i eta_i Gm_i = z  exactly and check |eta_i| <= 1 up to the slack
    M = [[Fr(Gm[i][k]) for i in range(8)] for k in range(8)]          # columns = merged generators
    for _trial in range(5):
        xi = [Fr(random.randint(-1000, 1000), 1000) for _ in gens]
        z = [sum(xi[j] * gens[j][k] for j in range(len(gens))) for k in range(8)]
        # Gaussian elimination with exact fractions
        Aug = [M[k][:] + [z[k]] for k in range(8)]
        for col in range(8):
            piv = max(range(col, 8), key=lambda rr: abs(Aug[rr][col]))
            assert Aug[piv][col] != 0
            Aug[col], Aug[piv] = Aug[piv], Aug[col]
            for rr in range(8):
                if rr != col:
                    fct = Aug[rr][col] / Aug[col][col]
                    Aug[rr] = [a - fct * b for a, b in zip(Aug[rr], Aug[col])]
        eta = [Aug[k][8] / Aug[k][k] for k in range(8)]
        # z is in the merged set (up to the slack box, which we bound through the inverse of M crudely):
        assert all(abs(e) <= 1 + Fr(1, 10 ** 6) for e in eta), [float(e) for e in eta]
        n += 1
print("merging of generators: %d random points checked" % n)
print("ALL UNIT TESTS PASSED")
