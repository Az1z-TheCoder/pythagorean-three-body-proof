#!/usr/bin/env python3
"""
Validated integration of Burrau's Pythagorean three-body problem (masses 3, 4, 5 at rest
on a 3-4-5 right triangle, G = 1), and a rigorous check that the lightest body escapes.

Everything is done in exact integer arithmetic (Python integers only, no floating point
enters any bound).  Floating point is used only to *choose* things whose choice cannot
affect correctness: step sizes and the frames Q.

Coordinates (centre of mass at the origin, total momentum zero):
    r = q3 - q2                 (relative position of the masses 4 and 5)
    q = q1                      (position of the mass 3);   R = q1 - (4 q2 + 5 q3)/9 = (4/3) q
State vector  x = (r_x, r_y, q_x, q_y, r'_x, r'_y, q'_x, q'_y).
Equations of motion, with g(d) = d / |d|^3:
    d_a = r,  d_b = q1 - q2 = (12 q + 5 r)/9,  d_c = q1 - q3 = (12 q - 4 r)/9
    r'' = -9 g(d_a) - 3 g(d_b) + 3 g(d_c)
    q'' = -4 g(d_b) - 5 g(d_c)
See PROOF.md for the mathematics (Lemmas 1 to 5) and README.md for an overview.
"""
import math
import sys
import time
from operator import mul

P = 256                 # number of fractional bits of the fixed-point format
ONE = 1 << P
TWO2P = 1 << (2 * P)


class NeedSmallerStep(Exception):
    """Raised when a bound cannot be established with the current step (never a soundness issue)."""


# --------------------------------------------------------------------------------------
# Ball arithmetic.  A ball is a pair (c, r) of integers, r >= 0; it denotes the real set
#     { x : | x * 2^P - c | <= r }.
# Every operation returns a ball that contains all possible exact results.
# --------------------------------------------------------------------------------------
def b_int(n):
    return (n << P, 0)


def b_add(x, y):
    return (x[0] + y[0], x[1] + y[1])


def b_sub(x, y):
    return (x[0] - y[0], x[1] + y[1])


def b_neg(x):
    return (-x[0], x[1])


def b_mul(x, y):
    c1, r1 = x
    c2, r2 = y
    # x*y - c1*c2 = c1*(y - c2) + (x - c1)*y ;  the two ">> P" (floors) lose less than 1 each
    return ((c1 * c2) >> P, ((abs(c1) * r2 + r1 * (abs(c2) + r2)) >> P) + 2)


def b_scale(x, n):
    """Exact multiplication by the integer n."""
    return (x[0] * n, x[1] * abs(n))


def b_div_int(x, n):
    """Division by the positive integer n."""
    return (x[0] // n, x[1] // n + 2)


def b_lo(x):
    return x[0] - x[1]


def b_hi(x):
    return x[0] + x[1]


def b_ends(lo, hi):
    """Ball containing the interval [lo, hi] (integers, lo <= hi)."""
    c = (lo + hi) >> 1
    return (c, max(hi - c, c - lo))


def b_inv(x):
    """1/x for a ball of positive numbers."""
    lo, hi = b_lo(x), b_hi(x)
    if lo <= 0:
        raise NeedSmallerStep("division by a ball that is not positive")
    return b_ends(TWO2P // hi, -((-TWO2P) // lo))


def b_sqrt(x):
    """Square root of a ball of non-negative numbers."""
    lo, hi = b_lo(x), b_hi(x)
    if lo < 0:
        raise NeedSmallerStep("square root of a ball that is not non-negative")
    return b_ends(math.isqrt(lo << P), math.isqrt(hi << P) + 1)


def b_div(x, y):
    return b_mul(x, b_inv(y))


def b_hull0(x):
    """Ball containing [0,1] * x  (the convex hull of the ball and 0)."""
    return b_ends(min(0, b_lo(x)), max(0, b_hi(x)))


def b_contains(big, small):
    return b_lo(big) <= b_lo(small) and b_hi(small) <= b_hi(big)


# --------------------------------------------------------------------------------------
# Truncated power series whose coefficients are balls.
# --------------------------------------------------------------------------------------
class Ser:
    __slots__ = ("c", "r", "a", "m")

    def __init__(self):
        self.c = []     # centres
        self.r = []     # radii
        self.a = []     # |centre|
        self.m = []     # |centre| + radius  (upper bound of the magnitude)

    def push(self, b):
        c, r = b
        a = -c if c < 0 else c
        self.c.append(c)
        self.r.append(r)
        self.a.append(a)
        self.m.append(a + r)

    def get(self, k):
        return (self.c[k], self.r[k])


def conv_raw(A, B, k):
    """sum_{i=0..k} A_i B_{k-i}: exact centre sum and an upper bound of the radius, both at scale 2^(2P)."""
    n = k + 1
    return (sum(map(mul, A.c[:n], B.c[k::-1])),
            sum(map(mul, A.a[:n], B.r[k::-1])) + sum(map(mul, A.r[:n], B.m[k::-1])))


def conv1_raw(A, B, k):
    """sum_{j=1..k} A_j B_{k-j}  (k >= 1), as conv_raw."""
    return (sum(map(mul, A.c[1:k + 1], B.c[k - 1::-1])),
            sum(map(mul, A.a[1:k + 1], B.r[k - 1::-1])) + sum(map(mul, A.r[1:k + 1], B.m[k - 1::-1])))


def shift(raw):
    """Bring a (centre, radius) pair from scale 2^(2P) back to scale 2^P, rounding outwards."""
    return (raw[0] >> P, (raw[1] >> P) + 2)


def lin9(a, A, b, B, k):
    """(a*A_k + b*B_k)/9 for integers a, b."""
    return ((a * A.c[k] + b * B.c[k]) // 9, (abs(a) * A.r[k] + abs(b) * B.r[k]) // 9 + 2)


# --------------------------------------------------------------------------------------
# Taylor coefficients of the solution, and of its derivative with respect to the initial point.
# --------------------------------------------------------------------------------------
def taylor(xb, h, K, GK=-1):
    """
    xb : list of 8 balls, a box of initial points x(0).
    h  : step, a positive fixed-point integer (exact number h / 2^P).
    Returns (X, G, smin):
      X[i].get(k), k = 0..K : ball containing  x_i^{[k]} h^k  for every initial point in the box, where
                              x^{[k]} is the k-th Taylor coefficient at time 0 of the solution through that point;
      G[i][j].get(k), k = 0..GK : ball containing  d( x_i^{[k]} h^k ) / d x_j(0)   (only if GK >= 0);
      smin[p] : lower bound (fixed point) of the squared distance of pair p over the box.
    Raises NeedSmallerStep if some pair distance is not bounded away from 0 on the box.
    """
    S = [Ser() for _ in range(8)]
    for i in range(8):
        S[i].push(xb[i])
    DX = [S[0], Ser(), Ser()]
    DY = [S[1], Ser(), Ser()]
    SS = [Ser(), Ser(), Ser()]      # s = |d|^2
    SJ = [Ser(), Ser(), Ser()]      # k * s_k
    U = [Ser(), Ser(), Ser()]       # u = s^(-3/2)
    FX = [Ser(), Ser(), Ser()]      # d_x * u
    FY = [Ser(), Ser(), Ser()]
    inv_s0 = [None] * 3
    smin = [None] * 3
    grad = GK >= 0
    if grad:
        QQ = [Ser(), Ser(), Ser()]  # q = s^(-5/2)
        G = [[Ser() for _ in range(8)] for _ in range(8)]
        for i in range(8):
            for j in range(8):
                G[i][j].push((ONE, 0) if i == j else (0, 0))
        GDX = [[G[0][j] for j in range(8)], [Ser() for _ in range(8)], [Ser() for _ in range(8)]]
        GDY = [[G[1][j] for j in range(8)], [Ser() for _ in range(8)], [Ser() for _ in range(8)]]
        GS = [[Ser() for _ in range(8)] for _ in range(3)]
        GU = [[Ser() for _ in range(8)] for _ in range(3)]
    else:
        G = None

    for k in range(K + 1):
        # pair vectors
        DX[1].push(lin9(12, S[2], 5, S[0], k))
        DY[1].push(lin9(12, S[3], 5, S[1], k))
        DX[2].push(lin9(12, S[2], -4, S[0], k))
        DY[2].push(lin9(12, S[3], -4, S[1], k))
        fx = [None] * 3
        fy = [None] * 3
        for p in range(3):
            dx, dy, ss, sj, u = DX[p], DY[p], SS[p], SJ[p], U[p]
            a = conv_raw(dx, dx, k)
            b = conv_raw(dy, dy, k)
            sk = shift((a[0] + b[0], a[1] + b[1]))
            ss.push(sk)
            sj.push((sk[0] * k, sk[1] * k))
            if k == 0:
                if b_lo(sk) <= 0:
                    raise NeedSmallerStep("pair distance not bounded away from zero")
                smin[p] = b_lo(sk)
                inv_s0[p] = b_inv(sk)
                u0 = b_mul(inv_s0[p], b_inv(b_sqrt(sk)))        # s^(-3/2)
                u.push(u0)
                if grad:
                    QQ[p].push(b_mul(u0, inv_s0[p]))            # s^(-5/2)
            else:
                # u = s^(-3/2):  u_k = -(1/(2 k s_0)) sum_{j=1..k} (2k + j) s_j u_{k-j}
                a = conv1_raw(ss, u, k)
                b = conv1_raw(sj, u, k)
                n = shift((2 * k * a[0] + b[0], 2 * k * a[1] + b[1]))
                u.push(b_div_int(b_neg(b_mul(n, inv_s0[p])), 2 * k))
                if grad and k <= GK:
                    # q = s^(-5/2):  q_k = -(1/(2 k s_0)) sum_{j=1..k} (2k + 3j) s_j q_{k-j}
                    q = QQ[p]
                    a = conv1_raw(ss, q, k)
                    b = conv1_raw(sj, q, k)
                    n = shift((2 * k * a[0] + 3 * b[0], 2 * k * a[1] + 3 * b[1]))
                    q.push(b_div_int(b_neg(b_mul(n, inv_s0[p])), 2 * k))
            fx[p] = shift(conv_raw(dx, u, k))
            fy[p] = shift(conv_raw(dy, u, k))
            FX[p].push(fx[p])
            FY[p].push(fy[p])
        if k < K:
            den = (k + 1) << P
            # accelerations:  r'' = -9 g_a - 3 g_b + 3 g_c ,   q'' = -4 g_b - 5 g_c
            acc = (
                (-9 * fx[0][0] - 3 * fx[1][0] + 3 * fx[2][0], 9 * fx[0][1] + 3 * fx[1][1] + 3 * fx[2][1]),
                (-9 * fy[0][0] - 3 * fy[1][0] + 3 * fy[2][0], 9 * fy[0][1] + 3 * fy[1][1] + 3 * fy[2][1]),
                (-4 * fx[1][0] - 5 * fx[2][0], 4 * fx[1][1] + 5 * fx[2][1]),
                (-4 * fy[1][0] - 5 * fy[2][0], 4 * fy[1][1] + 5 * fy[2][1]),
            )
            new = []
            for i in range(4):          # x_{k+1} h^{k+1} = h * (v_k h^k) / (k+1)
                new.append(((h * S[4 + i].c[k]) // den, (h * S[4 + i].r[k]) // den + 2))
            for i in range(4):
                new.append(((h * acc[i][0]) // den, (h * acc[i][1]) // den + 2))

        if grad and k <= GK:
            newg = [[None] * 8 for _ in range(8)]
            for j in range(8):
                GDX[1][j].push(lin9(12, G[2][j], 5, G[0][j], k))
                GDY[1][j].push(lin9(12, G[3][j], 5, G[1][j], k))
                GDX[2][j].push(lin9(12, G[2][j], -4, G[0][j], k))
                GDY[2][j].push(lin9(12, G[3][j], -4, G[1][j], k))
                gfx = [None] * 3
                gfy = [None] * 3
                for p in range(3):
                    dx, dy, u, q = DX[p], DY[p], U[p], QQ[p]
                    gdx, gdy, gs, gu = GDX[p][j], GDY[p][j], GS[p][j], GU[p][j]
                    a = conv_raw(dx, gdx, k)
                    b = conv_raw(dy, gdy, k)
                    gs.push(shift((2 * (a[0] + b[0]), 2 * (a[1] + b[1]))))          # ds = 2 (d . dd)
                    a = conv_raw(q, gs, k)
                    gu.push(((-3 * a[0]) >> (P + 1), ((3 * a[1]) >> (P + 1)) + 2))  # du = -(3/2) s^(-5/2) ds
                    a = conv_raw(gdx, u, k)
                    b = conv_raw(dx, gu, k)
                    gfx[p] = shift((a[0] + b[0], a[1] + b[1]))
                    a = conv_raw(gdy, u, k)
                    b = conv_raw(dy, gu, k)
                    gfy[p] = shift((a[0] + b[0], a[1] + b[1]))
                if k < GK:
                    den = (k + 1) << P
                    gacc = (
                        (-9 * gfx[0][0] - 3 * gfx[1][0] + 3 * gfx[2][0], 9 * gfx[0][1] + 3 * gfx[1][1] + 3 * gfx[2][1]),
                        (-9 * gfy[0][0] - 3 * gfy[1][0] + 3 * gfy[2][0], 9 * gfy[0][1] + 3 * gfy[1][1] + 3 * gfy[2][1]),
                        (-4 * gfx[1][0] - 5 * gfx[2][0], 4 * gfx[1][1] + 5 * gfx[2][1]),
                        (-4 * gfy[1][0] - 5 * gfy[2][0], 4 * gfy[1][1] + 5 * gfy[2][1]),
                    )
                    for i in range(4):
                        newg[i][j] = ((h * G[4 + i][j].c[k]) // den, (h * G[4 + i][j].r[k]) // den + 2)
                    for i in range(4):
                        newg[4 + i][j] = ((h * gacc[i][0]) // den, (h * gacc[i][1]) // den + 2)
            if k < GK:
                for i in range(8):
                    for j in range(8):
                        G[i][j].push(newg[i][j])
        if k < K:
            for i in range(8):
                S[i].push(new[i])
    return S, G, smin


# --------------------------------------------------------------------------------------
# A priori enclosures (existence of the solution on a whole step).
# --------------------------------------------------------------------------------------
def rough_enclosure(xb, h, infl_num=1, infl_den=4, tries=4):
    """
    Find a box Y (list of 8 balls) such that   xb + [0,1] * h f(B) = Y  is contained in B   for a box B.
    By the classical enclosure theorem (PROOF.md, Lemma 1) every solution starting in xb then exists on
    [0, h] and stays in Y.   Returns (Y, smin) or raises NeedSmallerStep.
    """
    S, _, _ = taylor(xb, h, 1)
    B = []
    for i in range(8):
        inc = b_hull0(S[i].get(1))                     # [0,1] * h f_i(xb)
        w = 2 * inc[1]
        inc = (inc[0], inc[1] + (w * infl_num) // infl_den + 4)
        B.append(b_add(xb[i], inc))
    for _ in range(tries):
        S, _, smin = taylor(B, h, 1)
        Y = [b_add(xb[i], b_hull0(S[i].get(1))) for i in range(8)]
        if all(b_contains(B[i], Y[i]) for i in range(8)):
            return Y, smin
        nb = []
        for i in range(8):
            if b_contains(B[i], Y[i]):
                nb.append(B[i])                     # keep the components that are already fine
            else:
                hl = b_ends(min(b_lo(B[i]), b_lo(Y[i])), max(b_hi(B[i]), b_hi(Y[i])))
                nb.append((hl[0], hl[1] + (hl[1] * infl_num) // infl_den + 4))
        B = nb
    raise NeedSmallerStep("no a priori enclosure of the solution")


def m_mul(A, B):
    """Product of two 8x8 matrices of balls."""
    out = []
    for i in range(8):
        Ai = A[i]
        row = []
        for j in range(8):
            c = 0
            r = 0
            for k in range(8):
                c1, r1 = Ai[k]
                c2, r2 = B[k][j]
                c += c1 * c2
                r += abs(c1) * r2 + r1 * (abs(c2) + r2)
            row.append((c >> P, (r >> P) + 2))
        out.append(row)
    return out


def variational_enclosure(G1, tries=6):
    """
    G1 = balls containing h * Df(x) for all x in the a priori enclosure Y.
    Find a matrix W of balls with   I + [0,1] * G1 * W   contained in W.  Then (PROOF.md, Lemma 2) the solution
    V(t) of V' = Df(x(t)) V, V(0) = I, satisfies V(t) in W for all t in [0, h].
    """
    ident = [[(ONE, 0) if i == j else (0, 0) for j in range(8)] for i in range(8)]

    def picard(W):
        GW = m_mul(G1, W)
        return [[b_add(ident[i][j], b_hull0(GW[i][j])) for j in range(8)] for i in range(8)]

    W = picard(picard(picard(ident)))
    for _ in range(tries):
        Wi = [[(c, r + (r >> 2) + (ONE >> (P - 8))) for (c, r) in row] for row in W]   # inflate
        Wn = picard(Wi)
        if all(b_contains(Wi[i][j], Wn[i][j]) for i in range(8) for j in range(8)):
            return Wn
        W = [[b_ends(min(b_lo(Wi[i][j]), b_lo(Wn[i][j])), max(b_hi(Wi[i][j]), b_hi(Wn[i][j])))
              for j in range(8)] for i in range(8)]
    raise NeedSmallerStep("no a priori enclosure of the variational solution")


# --------------------------------------------------------------------------------------
# One step of the flow:  enclosures of  phi_h(c)  and of  D phi_h  over a box.
# --------------------------------------------------------------------------------------
def flow_step(c, X, h, order, gorder):
    """
    c : point (8 fixed-point integers);  X : box (8 balls) containing c;  h : step.
    Returns (y, J, info) with
      y[i]    ball containing the i-th component of phi_h(c),
      J[i][j] ball containing d(phi_h)_i/dx_j (z) for every z in X,
    where phi_h is the time-h map of the flow.  Every solution starting in X exists on [0, h], stays in the box
    info["Y"], and no two bodies collide there.  Raises NeedSmallerStep if a sufficient condition fails for this h.
    """
    # 1. existence and rough enclosure on [0, h]   (PROOF.md, Lemma 1)
    Y, smin = rough_enclosure(X, h)
    # 2. Taylor coefficients over the rough enclosure: they bound the remainders
    SB, GB, _ = taylor(Y, h, order + 1, gorder + 1)
    G1 = [[GB[i][j].get(1) for j in range(8)] for i in range(8)]
    W = variational_enclosure(G1)                      # PROOF.md, Lemma 2
    # 3. the centre:  phi_h(c) in  sum_{k<=order} c^{[k]} h^k  +  x^{[order+1]}(Y) h^{order+1}
    SC, _, _ = taylor([(ci, 0) for ci in c], h, order)
    y = [(sum(SC[i].c) + SB[i].c[order + 1], sum(SC[i].r) + SB[i].r[order + 1]) for i in range(8)]
    # 4. the derivative over X:
    #    D phi_h(z) in  sum_{k<=gorder} D z^{[k]} h^k  +  ( D x^{[gorder+1]}(Y) h^{gorder+1} ) W
    _, GX, _ = taylor(X, h, gorder, gorder)
    GR = [[GB[i][j].get(gorder + 1) for j in range(8)] for i in range(8)]
    RJ = m_mul(GR, W)
    J = [[(sum(GX[i][j].c) + RJ[i][j][0], sum(GX[i][j].r) + RJ[i][j][1]) for j in range(8)] for i in range(8)]
    info = {"smin": smin, "Y": Y,
            "rem": max(SB[i].r[order + 1] + abs(SB[i].c[order + 1]) for i in range(8)),
            "jrem": max(abs(RJ[i][j][0]) + RJ[i][j][1] for i in range(8) for j in range(8))}
    return y, J, info


# --------------------------------------------------------------------------------------
# Sets: zonotopes   { c + sum_j xi_j g_j : |xi_j| <= 1 }   with exact fixed-point generators g_j.
# A linear map sends a zonotope to a zonotope exactly, so no wrapping occurs in the propagation.  New errors enter
# as new generators; to keep their number bounded, old generators are merged from time to time into 8 generators
# (a box in a frame adapted to them).  Merging is organised in levels, so an error is re-boxed only O(log N) times.
# Floating point is used only to choose the frames; their use is validated in integer arithmetic.
# --------------------------------------------------------------------------------------
def jacobi_eigenvectors(S, sweeps=12):
    """Eigenvectors (as columns of a float matrix V[i][j]) of a symmetric 8x8 float matrix, cyclic Jacobi."""
    n = 8
    A = [row[:] for row in S]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(sweeps):
        off = sum(A[i][j] ** 2 for i in range(n) for j in range(n) if i != j)
        if off == 0.0:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if A[p][q] == 0.0:
                    continue
                theta = (A[q][q] - A[p][p]) / (2.0 * A[p][q])
                t = (1.0 if theta >= 0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                cs = 1.0 / math.sqrt(t * t + 1.0)
                sn = t * cs
                for k in range(n):
                    akp, akq = A[k][p], A[k][q]
                    A[k][p], A[k][q] = cs * akp - sn * akq, sn * akp + cs * akq
                for k in range(n):
                    apk, aqk = A[p][k], A[q][k]
                    A[p][k], A[q][k] = cs * apk - sn * aqk, sn * apk + cs * aqk
                for k in range(n):
                    vkp, vkq = V[k][p], V[k][q]
                    V[k][p], V[k][q] = cs * vkp - sn * vkq, sn * vkp + cs * vkq
    return V


FRAME_BITS = 62


def choose_frame(gens):
    """A frame (8x8 exact fixed-point matrix, approximately orthogonal) adapted to the generators (principal axes)."""
    scale = max((abs(x) for g in gens for x in g), default=0)
    ident = [[ONE if i == j else 0 for j in range(8)] for i in range(8)]
    if scale == 0:
        return ident
    F = [[x / scale for x in g] for g in gens]
    S = [[sum(f[i] * f[j] for f in F) for j in range(8)] for i in range(8)]
    V = jacobi_eigenvectors(S)
    if not all(math.isfinite(v) for row in V for v in row):
        return ident
    return [[int(round(V[i][j] * (1 << FRAME_BITS))) << (P - FRAME_BITS) for j in range(8)] for i in range(8)]


def frame_inverse_bound(Q):
    """
    Q: 8x8 matrix of exact fixed-point numbers.  Returns delta (fixed point) such that Q is invertible and every
    entry of Q^{-1} - Q^T has absolute value <= delta.   (E = I - Q^T Q, ||E|| < 1, Q^{-1} = (I - E)^{-1} Q^T.)
    Returns None if Q is too far from orthogonal for this argument.
    """
    worst = 0
    for i in range(8):
        row = 0
        for j in range(8):
            e = (TWO2P if i == j else 0) - sum(Q[k][i] * Q[k][j] for k in range(8))
            row += abs(e)
        worst = max(worst, row)
    eps = (worst >> P) + 1                                   # ||E||_inf  <= eps / 2^P
    if 2 * eps >= ONE:
        return None
    norm_qt = max(sum(abs(Q[i][j]) for i in range(8)) for j in range(8))      # ||Q^T||_inf
    return (eps * norm_qt) // (ONE - eps) + 2


def merge_generators(gens):
    """
    Returns 8 generators (an 8x8 list, generator = list of 8 integers) and an 8-vector slack (integers) such that
        { sum_j xi_j g_j : |xi_j| <= 1 }  is contained in  { sum_i eta_i G_i + s : |eta_i| <= 1, |s_k| <= slack_k }.
    """
    Q = choose_frame(gens)
    delta = frame_inverse_bound(Q)
    if delta is None:
        Q = [[ONE if i == j else 0 for j in range(8)] for i in range(8)]
        delta = frame_inverse_bound(Q)
    # coordinates in the frame: y = Q^{-1} z,  |y_i| <= sum_j ( |(Q^T g_j)_i| + delta * |g_j|_1 ) =: rho_i
    cols = [[Q[k][i] for k in range(8)] for i in range(8)]
    rho = [0] * 8
    for g in gens:
        n1 = sum(map(abs, g))
        for i in range(8):
            rho[i] += ((abs(sum(map(mul, cols[i], g))) + delta * n1) >> P) + 1
    # z = Q y = sum_i y_i Q e_i : generators rho_i * (i-th column of Q), rounded; rounding error < 1 unit each
    G = [[(cols[i][k] * rho[i]) >> P for k in range(8)] for i in range(8)]
    slack = [8] * 8
    return G, slack


class Zonotope:
    BLOCKS = 8          # number of blocks on a level that triggers a merge into the next level

    def __init__(self, c):
        self.c = list(c)
        self.levels = [[]]          # levels[l] = list of blocks, a block = list of generators

    def generators(self):
        for lev in self.levels:
            for blk in lev:
                for g in blk:
                    yield g

    def radii(self):
        r = [0] * 8
        for g in self.generators():
            for i in range(8):
                r[i] += abs(g[i])
        return r

    def box(self):
        return [(self.c[i], ri) for i, ri in enumerate(self.radii())]

    def count(self):
        return sum(len(blk) for lev in self.levels for blk in lev)

    def advance(self, y, J):
        """Replace the set S by an enclosure of phi_h(S), given y = phi_h(c) and J = D phi_h over the box of S."""
        rad = self.radii()
        Jc = [[J[i][k][0] for k in range(8)] for i in range(8)]
        # phi(c + z) in  y + J_z z ,  J_z z = Jc z + (J_z - Jc) z ,  |((J_z - Jc) z)_i| <= sum_k rad(J_ik) rad_k
        err = [y[i][1] + ((sum(J[i][k][1] * rad[k] for k in range(8)) >> P) + 1) for i in range(8)]
        n = 0
        for lev in self.levels:
            for b, blk in enumerate(lev):
                lev[b] = [[sum(map(mul, Jc[i], g)) >> P for i in range(8)] for g in blk]
                n += len(blk)
        for i in range(8):
            err[i] += n                         # rounding of the n new generators (less than 1 unit each)
        self.c = [y[i][0] for i in range(8)]
        self._push(0, [[err[i] if i == k else 0 for k in range(8)] for i in range(8) if err[i]])

    def _push(self, level, block):
        if not block:
            return
        while len(self.levels) <= level:
            self.levels.append([])
        self.levels[level].append(block)
        if len(self.levels[level]) >= self.BLOCKS:
            gens = [g for blk in self.levels[level] for g in blk]
            self.levels[level] = []
            G, slack = merge_generators(gens)
            self._push(level + 1, [g for g in G if any(g)])
            self._push(0, [[slack[i] if i == k else 0 for k in range(8)] for i in range(8)])


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------
H_BITS = 40      # steps are multiples of 2^-H_BITS


def pair_scales(c):
    """Float helper for choosing the step: for each pair, distance / (relative speed + free-fall speed)."""
    f = [x / ONE for x in c]
    rx, ry, qx, qy, wx, wy, ux, uy = f
    pairs = [((rx, ry), (wx, wy)),
             (((12 * qx + 5 * rx) / 9, (12 * qy + 5 * ry) / 9), ((12 * ux + 5 * wx) / 9, (12 * uy + 5 * wy) / 9)),
             (((12 * qx - 4 * rx) / 9, (12 * qy - 4 * ry) / 9), ((12 * ux - 4 * wx) / 9, (12 * uy - 4 * wy) / 9))]
    out = []
    for d, v in pairs:
        dist = math.hypot(*d)
        out.append(dist / (math.hypot(*v) + math.sqrt(24.0 / dist)))
    return min(out)


def to_step(hf):
    """Float -> fixed-point step that is an exact multiple of 2^-H_BITS (at least one unit)."""
    return max(1, int(hf * (1 << H_BITS))) << (P - H_BITS)


def dec(c, digits=30, up=False):
    """Decimal string of the fixed-point number c / 2^P, rounded downwards (or upwards if up=True)."""
    v = -((-c * 10 ** digits) >> P) if up else (c * 10 ** digits) >> P
    s = "-" if v < 0 else ""
    v = abs(v)
    return "%s%d.%0*d" % (s, v // 10 ** digits, digits, v % 10 ** digits)


def ball_str(b, digits=24):
    """(centre, radius) as decimal strings such that the printed interval contains the ball."""
    c, r = b
    centre = dec(c, digits)                              # truncated: error below 10^-digits
    rad = r * 10 ** (digits + 6) + (ONE * 10 ** 6)       # (radius + 10^-digits) at scale 2^P 10^(digits+6)
    v = -((-rad) >> P)                                   # rounded upwards, in units of 10^-(digits+6)
    e = len(str(v)) - 1
    keep = 4                                             # significant digits of the radius, rounded upwards
    if e >= keep:
        v = -((-v) // 10 ** (e - keep + 1))
        if len(str(v)) > keep:
            v //= 10
            e += 1
        mant = str(v)
    else:
        mant = str(v).ljust(keep, "0")
    return centre, "%s.%se%+03d" % (mant[0], mant[1:keep], e - digits - 6)


def pair_dist2(X):
    """Balls containing the squared distances |q2-q3|^2, |q1-q2|^2, |q1-q3|^2 over the box X."""
    rx, ry, qx, qy = X[:4]
    out = [b_add(b_mul(rx, rx), b_mul(ry, ry))]
    for k in (5, -4):
        dx = b_div_int(b_add(b_scale(qx, 12), b_scale(rx, k)), 9)
        dy = b_div_int(b_add(b_scale(qy, 12), b_scale(ry, k)), 9)
        out.append(b_add(b_mul(dx, dx), b_mul(dy, dy)))
    return out


def energy(X):
    """Ball containing the total energy for every state in the box X (list of 8 balls)."""
    rx, ry, qx, qy, wx, wy, ux, uy = X
    nine = b_int(9)

    def comb(a, A, b, B):
        return b_div_int(b_add(b_scale(A, a), b_scale(B, b)), 9)

    def inv_norm(x, y):
        return b_inv(b_sqrt(b_add(b_mul(x, x), b_mul(y, y))))

    bx, by = comb(12, qx, 5, rx), comb(12, qy, 5, ry)
    cx, cy = comb(12, qx, -4, rx), comb(12, qy, -4, ry)
    # kinetic: (1/2) mu_b |r'|^2 + (1/2) mu_R |R'|^2 = (10/9)|r'|^2 + 2 |q'|^2   (mu_b = 20/9, mu_R = 9/4, R = 4q/3)
    kin = b_add(b_div_int(b_scale(b_add(b_mul(wx, wx), b_mul(wy, wy)), 10), 9),
                b_scale(b_add(b_mul(ux, ux), b_mul(uy, uy)), 2))
    pot = b_add(b_add(b_scale(inv_norm(rx, ry), 20), b_scale(inv_norm(bx, by), 12)), b_scale(inv_norm(cx, cy), 15))
    return b_sub(kin, pot)


def integrate(t_end, order=28, gorder=8, tol_exp=-32, checkpoints=(), log=sys.stderr, state=None,
              adapt_gorder=True, gorder_max=None):
    """
    Validated integration from the exact initial data (or from `state` = (t, Zonotope)) up to time t_end, a float
    that is a multiple of 2^-H_BITS.  Returns (t, Z, stats, records); records maps each checkpoint time (fixed
    point) to the box containing the state at that time.
    Everything that makes the result valid is in flow_step and Zonotope.advance; this loop only chooses h.
    """
    if state is None:
        t = 0
        Z = Zonotope([3 * ONE, 0, ONE, 3 * ONE, 0, 0, 0, 0])      # r = (3,0), q1 = (1,3), at rest: exact
    else:
        t, Z = state
    if gorder_max is None:
        gorder_max = order - 2
    tol = ONE >> int(-tol_exp * math.log2(10))
    T = int(t_end * (1 << H_BITS)) << (P - H_BITS)
    cps = sorted(int(x * (1 << H_BITS)) << (P - H_BITS) for x in checkpoints if t < int(x * (1 << H_BITS)) << (P - H_BITS) < T)
    cps.append(T)
    records = {}
    stats = {"steps": 0, "rejected": 0, "dmin2": [None, None, None], "dmin2_upper": [None, None, None],
             "hmin": None, "max_gens": 0, "gorder_max": gorder}
    hf = 0.05 * pair_scales(Z.c)
    wall = time.time()
    while t < T:
        target = cps[0]
        h = to_step(hf)
        last = False
        if t + h >= target:
            h = target - t
            last = True
        X = Z.box()
        for p, s2 in enumerate(pair_dist2(X)):
            if stats["dmin2_upper"][p] is None or b_hi(s2) < stats["dmin2_upper"][p]:
                stats["dmin2_upper"][p] = b_hi(s2)
        try:
            y, J, info = flow_step(Z.c, X, h, order, gorder)
        except NeedSmallerStep:
            stats["rejected"] += 1
            hf = (h / ONE) * 0.5
            if hf < 2.0 ** -H_BITS:
                raise RuntimeError("step size underflow at t = %s" % dec(t, 12))
            continue
        rem = info["rem"]
        if rem > tol and h > (1 << (P - H_BITS)):
            stats["rejected"] += 1
            hf = (h / ONE) * max(0.3, 0.9 * (tol / rem) ** (1.0 / (order + 1)))
            continue
        # how much of the new error comes from the inaccuracy of J ?
        erad = max(yi[1] for yi in y)
        jw = max(sum(J[i][k][1] * X[k][1] for k in range(8)) for i in range(8)) >> P
        Z.advance(y, J)
        t += h
        stats["steps"] += 1
        for p in range(3):
            if stats["dmin2"][p] is None or info["smin"][p] < stats["dmin2"][p]:
                stats["dmin2"][p] = info["smin"][p]
        if stats["hmin"] is None or h < stats["hmin"]:
            stats["hmin"] = h
        stats["max_gens"] = max(stats["max_gens"], Z.count())
        if adapt_gorder:
            if jw > erad and gorder < gorder_max:
                gorder += 1
            elif 1000 * jw < erad and gorder > 4:
                gorder -= 1
            stats["gorder_max"] = max(stats["gorder_max"], gorder)
        fac = 2.0 if rem == 0 else min(2.0, max(0.3, 0.9 * (tol / rem) ** (1.0 / (order + 1))))
        hf = min((h / ONE) * fac if not last else hf, 0.25)
        if last:
            cps.pop(0)
            X = Z.box()
            records[t] = X
            if log:
                en = energy(X)
                mr = max(x[1] for x in X)
                print("t = %-8s steps %6d  rejected %4d  gens %4d  gorder %2d  max radius 1e%+.1f  energy+769/60 = %.3e +- %.1e  [%.0fs]" % (
                    dec(t, 4), stats["steps"], stats["rejected"], Z.count(), gorder,
                    math.log10(mr / ONE) if mr else -999,
                    (en[0] * 60 + 769 * ONE) / (60 * ONE), en[1] / ONE, time.time() - wall), file=log, flush=True)
    return t, Z, stats, records


# --------------------------------------------------------------------------------------
# The escape criterion (PROOF.md, Lemma 5), checked in ball arithmetic on a box X at time T.
# --------------------------------------------------------------------------------------
def escape_check(X, A_num=29, A_den=25):
    """
    X: box (8 balls) containing the state at time T.  A = A_num/A_den is the free parameter of the lemma.
    Returns (ok, report).  ok is True only if every hypothesis of the lemma holds for *every* state in X.
    """
    rx, ry, qx, qy, wx, wy, ux, uy = X
    A = b_div_int(b_int(A_num), A_den)
    qn = b_sqrt(b_add(b_mul(qx, qx), b_mul(qy, qy)))                 # |q1|
    rho = b_div_int(b_scale(qn, 4), 3)                               # rho = |R| = (4/3)|q1|
    rhodot = b_div_int(b_scale(b_div(b_add(b_mul(qx, ux), b_mul(qy, uy)), qn), 4), 3)
    Rdot = b_div_int(b_scale(b_sqrt(b_add(b_mul(ux, ux), b_mul(uy, uy))), 4), 3)      # |R'|
    rn = b_sqrt(b_add(b_mul(rx, rx), b_mul(ry, ry)))                 # |r|
    hb = b_sub(b_div_int(b_add(b_mul(wx, wx), b_mul(wy, wy)), 2), b_scale(b_inv(rn), 9))   # binary energy / reduced mass
    ell = b_sub(b_mul(rx, wy), b_mul(ry, wx))                        # binary angular momentum / reduced mass
    D0 = b_sub(rho, b_div_int(b_scale(A, 5), 9))
    rep = {"A": A, "rho": rho, "rhodot": rhodot, "Rdot": Rdot, "r": rn, "h": hb, "ell": ell, "D0": D0}
    conds = {}
    conds["D0 > 0"] = b_lo(D0) > 0
    conds["rhodot > 0"] = b_lo(rhodot) > 0
    conds["h < 0"] = b_hi(hb) < 0
    if not all(conds.values()):
        return False, rep, conds
    F = b_sub(b_div_int(b_mul(rhodot, rhodot), 2), b_scale(b_inv(D0), 12))
    rep["F"] = F
    conds["F > 0"] = b_lo(F) > 0
    if not conds["F > 0"]:
        return False, rep, conds
    vinf = b_sqrt(b_scale(F, 2))
    Vmax = b_add(Rdot, b_scale(b_inv(b_mul(vinf, D0)), 12))
    D0sq = b_mul(D0, D0)
    dh = b_mul(b_div(b_scale(A, 12), D0sq), b_add(b_int(1), b_div(Vmax, b_scale(vinf, 2))))
    hmax = b_add(hb, dh)
    rep.update({"vinf": vinf, "Vmax": Vmax, "dh": dh, "hmax": hmax})
    conds["hmax < 0"] = b_hi(hmax) < 0
    if not conds["hmax < 0"]:
        return False, rep, conds
    Astar = b_div(b_int(9), b_neg(hmax))
    dell = b_div(b_scale(b_mul(A, A), 3), b_mul(vinf, D0sq))
    absell_lo = max(0, min(abs(b_lo(ell)), abs(b_hi(ell))) if b_lo(ell) * b_hi(ell) > 0 else 0)
    rep.update({"Astar": Astar, "dell": dell})
    conds["A* < A"] = b_hi(Astar) < b_lo(A)
    conds["|ell| > dell"] = absell_lo > b_hi(dell)
    return all(conds.values()), rep, conds
