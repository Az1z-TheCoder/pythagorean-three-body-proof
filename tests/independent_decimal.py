#!/usr/bin/env python3
"""
Independent, NON-rigorous, high-precision integration of the Pythagorean three-body problem,
used only as a cross-check of the rigorous enclosures (it shares no code with pythagorean.py):
inertial coordinates of the three bodies (12 variables), decimal floating point with 80 digits,
Taylor method of order 44 with a step chosen from the size of the last coefficients.
Usage: independent_decimal.py T dt_out  ->  lines "T t x1 y1 vx1 vy1 x2 ... vy3"
"""
import sys
from decimal import Decimal as D, getcontext
getcontext().prec = 80
ORDER = 44
TOL = D("1e-58")
M = [D(3), D(4), D(5)]
PAIRS = [(0, 1), (0, 2), (1, 2)]


def coefficients(st):
    x = [[st[4 * b]] for b in range(3)]
    y = [[st[4 * b + 1]] for b in range(3)]
    vx = [[st[4 * b + 2]] for b in range(3)]
    vy = [[st[4 * b + 3]] for b in range(3)]
    dx = [[] for _ in PAIRS]; dy = [[] for _ in PAIRS]; s = [[] for _ in PAIRS]; u = [[] for _ in PAIRS]
    for k in range(ORDER + 1):
        ax = [D(0)] * 3; ay = [D(0)] * 3
        for p, (i, j) in enumerate(PAIRS):
            dx[p].append(x[j][k] - x[i][k]); dy[p].append(y[j][k] - y[i][k])
            s[p].append(sum(dx[p][a] * dx[p][k - a] + dy[p][a] * dy[p][k - a] for a in range(k + 1)))
            if k == 0:
                u[p].append(1 / (s[p][0] * s[p][0].sqrt()))
            else:
                acc = sum((D(-3) * a / 2 - (k - a)) * s[p][a] * u[p][k - a] for a in range(1, k + 1))
                u[p].append(acc / (k * s[p][0]))
            fx = sum(dx[p][a] * u[p][k - a] for a in range(k + 1))
            fy = sum(dy[p][a] * u[p][k - a] for a in range(k + 1))
            ax[i] += M[j] * fx; ay[i] += M[j] * fy
            ax[j] -= M[i] * fx; ay[j] -= M[i] * fy
        for b in range(3):
            x[b].append(vx[b][k] / (k + 1)); y[b].append(vy[b][k] / (k + 1))
            vx[b].append(ax[b] / (k + 1)); vy[b].append(ay[b] / (k + 1))
    return x, y, vx, vy


def horner(c, h):
    r = D(0)
    for k in range(ORDER, -1, -1):
        r = r * h + c[k]
    return r


def evaluate(co, h):
    x, y, vx, vy = co
    out = []
    for b in range(3):
        out += [horner(x[b], h), horner(y[b], h), horner(vx[b], h), horner(vy[b], h)]
    return out


def main():
    T = D(sys.argv[1]); dt = D(sys.argv[2])
    st = [D(1), D(3), D(0), D(0), D(-2), D(-1), D(0), D(0), D(1), D(-1), D(0), D(0)]
    t = D(0); tnext = D(0); n = 0
    while t < T:
        co = coefficients(st)
        h = None
        for k in (ORDER - 1, ORDER):
            m = max(abs(c[k]) for grp in co for c in grp)
            if m > 0:
                hh = (TOL / m) ** (D(1) / k)
                h = hh if h is None or hh < h else h
        h = h * D("0.7")
        if t + h > T:
            h = T - t
        while tnext <= t + h and tnext <= T:
            print("T", tnext, *evaluate(co, tnext - t)); sys.stdout.flush()
            tnext += dt
        st = evaluate(co, h); t += h; n += 1
    print("# steps", n, file=sys.stderr)


main()
