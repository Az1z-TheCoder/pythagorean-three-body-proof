#!/usr/bin/env python3
"""
Draws figures/orbit.png.  The curves come from the fast non-rigorous integrator tests/taylor_quad.c
(illustration only); the dashed bounds are the proved ones (results/proof_output.txt).

    gcc -O2 -o taylor_quad tests/taylor_quad.c -lquadmath -lm
    ./taylor_quad 64 1e-30 0 0 0.002 | awk '/^T /{print $2,$3,$4,$7,$8,$11,$12}' > dense.txt
    ./taylor_quad 70 1e-26 0 0 -1    | awk '/^T /{print $2,$3,$4,$7,$8,$11,$12}' > steps70.txt
    python3 figures/make_figure.py dense.txt steps70.txt figures/orbit.png
"""
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = np.loadtxt(sys.argv[1])                     # uniform sampling, for the orbit picture (t <= 64)
t = d[:, 0]; q1 = d[:, 1:3]; q2 = d[:, 3:5]; q3 = d[:, 5:7]
s = np.loadtxt(sys.argv[2])                     # one point per integration step (resolves the close approaches)
ts = s[:, 0]; p1 = s[:, 1:3]; p2 = s[:, 3:5]; p3 = s[:, 5:7]
INK, INK2, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#f1f1f1"
C = ["#257de0", "#f47230", "#00b894"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2, "text.color": INK})
fig = plt.figure(figsize=(12.5, 6.6), dpi=160, facecolor="white")
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25], hspace=0.30, wspace=0.14, left=0.05, right=0.975, top=0.89, bottom=0.09)
ax = fig.add_subplot(gs[:, 0])
for q, c in zip((q1, q2, q3), C):
    ax.plot(q[:, 0], q[:, 1], color=c, lw=1.1, solid_capstyle="round")
    ax.plot(q[0, 0], q[0, 1], "o", ms=7.5, color=c, mec="white", mew=1.6, zorder=5)
lab = dict(color=INK, fontsize=10, zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
ax.text(1.45, 3.35, "mass 3", **lab)
ax.text(-4.35, -1.12, "mass 4", **lab)
ax.text(1.55, -1.75, "mass 5", **lab)
ax.plot([1.5, 1.12], [-1.45, -1.1], color=INK2, lw=0.8)
ax.text(0.25, 8.9, "the mass 3\nescapes", ha="left", **lab)
ax.text(0.9, -4.55, "the masses 4 and 5\nstay together", ha="left", **lab)
ax.plot([0.85, -0.75], [-4.0, -3.15], color=INK2, lw=0.8)
ax.set_aspect("equal"); ax.set_xlim(-5.0, 4.6); ax.set_ylim(-5.6, 10.6)
ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.set_title("Orbits for 0 ≤ t ≤ 64 (dots: the bodies at t = 0, at rest)", loc="left", fontsize=11, color=INK, pad=8)
ax.set_xlabel("x"); ax.set_ylabel("y")

rho = (4.0 / 3.0) * np.hypot(p1[:, 0], p1[:, 1])
r = np.hypot(p3[:, 0] - p2[:, 0], p3[:, 1] - p2[:, 1])
a1 = fig.add_subplot(gs[0, 1])
a1.axvspan(64, 70, color=SHADE, lw=0)
a1.plot(ts, rho, color=INK, lw=1.6)
tt = np.array([64.0, 70.0])
a1.plot(tt, 14.026 + 2.1476 * (tt - 64), color=INK2, lw=1.2, ls=(0, (4, 3)))
a1.set_title("Distance from the mass 3 to the centre of mass of the other two", loc="left", fontsize=11, color=INK, pad=8)
a1.set_ylim(0, 30); a1.set_xlim(0, 70)
a1.text(63.2, 27.5, "proved for all t ≥ 64:\nabove the dashed line\n14.026 + 2.147 (t − 64)", ha="right", va="top", color=INK, fontsize=9.5)
a2 = fig.add_subplot(gs[1, 1], sharex=a1)
a2.axvspan(64, 70, color=SHADE, lw=0)
a2.semilogy(ts, r, color=INK, lw=1.1)
k = np.argmin(r)
a2.plot(ts[k], r[k], "o", ms=6, color=INK, mec="white", mew=1.2, zorder=5)
a2.text(ts[k] + 1.2, r[k] * 0.95, "closest approach, about 4.1·10⁻⁴ at t ≈ 15.83", va="center", color=INK, fontsize=9.5)
a2.plot([64, 70], [1.1232, 1.1232], color=INK2, lw=1.2, ls=(0, (4, 3)))
a2.set_title("Distance between the masses 4 and 5 (logarithmic scale)", loc="left", fontsize=11, color=INK, pad=8)
a2.text(63.2, 2.2e-3, "proved for all t ≥ 64:\nbelow the dashed line 1.1232", ha="right", va="center", color=INK, fontsize=9.5)
a2.set_ylim(1.5e-4, 12); a2.set_xlabel("time t")
for a in (a1, a2):
    a.grid(True, which="major", color=GRID, lw=0.6); a.set_axisbelow(True)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
plt.setp(a1.get_xticklabels(), visible=False)
fig.suptitle("Burrau's Pythagorean three-body problem", x=0.05, ha="left", fontsize=14, color=INK, y=0.975)
fig.savefig(sys.argv[3], facecolor="white")
