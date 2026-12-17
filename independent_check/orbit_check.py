"""
Independent floating-point check of the Pythagorean three-body orbit.

Written by Claude (AI) at Abdulaziz Alsahali's request and reviewed by him.
This is NOT part of the proof. It is an ordinary (non-rigorous) numerical
integration, used only to see the mass 3 being thrown out and to check that
plain floating-point numbers land inside the bounds proved by prove.py.

Run:  pip install numpy scipy matplotlib && python3 independent_check/orbit_check.py
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------------------------------------------------------- Session 1
# Masses 3, 4, 5 at rest on a 3-4-5 triangle, G = 1.
M = np.array([3.0, 4.0, 5.0])
Q0 = np.array([[1.0, 3.0], [-2.0, -1.0], [1.0, -1.0]])
V0 = np.zeros((3, 2))
T_END = 70.0


def rhs(t, y):
    """y = [x1, y1, x2, y2, x3, y3, vx1, vy1, ...]. Returns dy/dt."""
    q = y[:6].reshape(3, 2)
    v = y[6:].reshape(3, 2)
    a = np.zeros((3, 2))
    for i in range(3):
        for j in range(3):
            if i != j:
                d = q[j] - q[i]
                a[i] += M[j] * d / np.linalg.norm(d) ** 3
    return np.concatenate([v.ravel(), a.ravel()])


def energy(y):
    q = y[:6].reshape(3, 2)
    v = y[6:].reshape(3, 2)
    kin = 0.5 * np.sum(M * np.sum(v**2, axis=1))
    pot = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            pot -= M[i] * M[j] / np.linalg.norm(q[i] - q[j])
    return kin + pot


# Adaptive high-order integrator: fixed-step RK4 fails at the t ~ 15.83 near-collision.
sol = solve_ivp(rhs, (0.0, T_END), np.concatenate([Q0.ravel(), V0.ravel()]),
                method="DOP853", rtol=1e-13, atol=1e-15, dense_output=True)
assert sol.success, sol.message


def state(t):
    y = sol.sol(t)
    return y[:6].reshape(3, 2), y


# ---------------------------------------------------------------- Session 2
def d1(t):  # mass 3 to the centre of mass of masses 4 and 5
    q, _ = state(t)
    return np.linalg.norm(q[0] - (4 * q[1] + 5 * q[2]) / 9)


def dist(i, j):
    return lambda t: np.linalg.norm(state(t)[0][i] - state(t)[0][j])


E0 = -769 / 60
ts = np.linspace(0, T_END, 140001)
energy_drift = max(abs(energy(sol.sol(t)) - E0) for t in ts[::100])

# ---------------------------------------------------------------- Session 3
def true_min(f, t_lo, t_hi):
    """Grid search, then refine the minimum with a bounded 1-D minimizer."""
    grid = np.linspace(t_lo, t_hi, 64001)
    vals = np.array([f(t) for t in grid])
    k = int(np.argmin(vals))
    a, b = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    r = minimize_scalar(f, bounds=(a, b), method="bounded", options={"xatol": 1e-14})
    return r.fun, r.x


checks = []


def check(name, value, lo, hi=np.inf):
    ok = lo <= value <= hi
    checks.append(ok)
    hi_s = "inf" if hi == np.inf else f"{hi:.9g}"
    print(f"{'PASS' if ok else 'FAIL'}  {name:<34} {value:.9g}   in [{lo:.9g}, {hi_s}]")


print(f"Steps taken by DOP853: {sol.t.size}")
print(f"Max energy drift from -769/60 on [0, {T_END:g}]: {energy_drift:.2e}\n")

m23, t23 = true_min(dist(1, 2), 0, 64)
m12, _ = true_min(dist(0, 1), 0, 64)
m13, _ = true_min(dist(0, 2), 0, 64)
check("min |q2-q3| on [0,64]", m23, 0.000404339, 0.000413857)
print(f"      (reached at t = {t23:.4f}; proof says near 15.83)")
check("min |q1-q2| on [0,64]", m12, 0.457930108, 0.472959164)
check("min |q1-q3| on [0,64]", m13, 0.069430867, 0.071322181)

for t in (64.0, 67.0, 70.0):
    check(f"d1(t) at t = {t:g}", d1(t), 14.026198 + 2.147636 * (t - 64))
    check(f"|q2-q3| at t = {t:g}", dist(1, 2)(t), 0.005844, 1.123100)

q64, _ = state(64.0)
print(f"\nq1(64) float   = ({q64[0,0]:.15f}, {q64[0,1]:.15f})")
print("q1(64) proved  = (3.454675694263464, 9.936207638706357)")
print(f"difference     = {np.linalg.norm(q64[0] - [3.454675694263464, 9.936207638706357]):.2e}"
      "  (chaos: errors grow ~1e9 by t = 64)")

# How much do float results at t = 64 depend on the integrator's tolerance?
alt = solve_ivp(rhs, (0.0, 64.0), np.concatenate([Q0.ravel(), V0.ravel()]),
                method="DOP853", rtol=1e-12, atol=1e-14)
spread = np.linalg.norm(alt.y[:2, -1] - q64[0])
print(f"same run with rtol 1e-12 instead of 1e-13 moves q1(64) by {spread:.2e}")

print(f"\n{sum(checks)}/{len(checks)} checks inside the proved bounds.")
if not all(checks):
    print("A FAIL here is expected to come from float error, not from the proof: 64-bit floats\n"
          "carry ~16 digits and the orbit multiplies errors by ~1e9, so the float position at\n"
          "t = 64 is only good to a few digits (see the tolerance test above). The 80-digit\n"
          "check in tests/independent_decimal.py is the one that lands inside every bound.")

# ---------------------------------------------------------------- figure
out = Path(__file__).with_name("orbit_check.png")
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 5.5))
qs = np.array([state(t)[0] for t in ts])
for i, (c, lab) in enumerate(zip(["tab:red", "tab:green", "tab:blue"], ["m=3", "m=4", "m=5"])):
    ax0.plot(qs[:, i, 0], qs[:, i, 1], color=c, lw=0.4, label=lab)
ax0.set_aspect("equal"); ax0.set_title("Paths, t = 0 to 70"); ax0.legend()
D1 = np.array([d1(t) for t in ts[::20]])
D23 = np.linalg.norm(qs[::20, 1] - qs[::20, 2], axis=1)
ax1.plot(ts[::20], D1, label="d1: mass 3 to centre of mass of 4 and 5")
ax1.plot(ts[::20], D23, label="|q2 - q3|")
tt = np.linspace(64, T_END, 50)
ax1.plot(tt, 14.026198 + 2.147636 * (tt - 64), "k--", label="proved lower bound on d1")
ax1.axhline(1.1231, color="gray", ls=":", label="proved upper bound on |q2 - q3|")
ax1.axvline(64, color="gray", lw=0.5)
ax1.set_xlabel("t"); ax1.set_title("Mass 3 is thrown out"); ax1.legend(fontsize=8)
fig.tight_layout(); fig.savefig(out, dpi=150)
print(f"Figure saved to {out}")
raise SystemExit(0 if all(checks) else 1)
