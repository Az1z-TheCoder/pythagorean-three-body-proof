# The Pythagorean three-body problem: a computer-assisted proof that the lightest body escapes

Three point masses 3, 4 and 5 are released at rest at the corners of a right triangle with sides 3, 4, 5,
each mass opposite the side of the same length, and move under Newtonian gravity ($G = 1$):

$$q_1(0) = (1, 3), \qquad q_2(0) = (-2, -1), \qquad q_3(0) = (1, -1), \qquad \dot q_i(0) = 0 .$$

The problem goes back to Meissel (1893) and Burrau (1913). Szebehely and Peters (1967) integrated it
numerically: after a long, tangled interplay with very close approaches, the mass 3 is thrown out and the
masses 4 and 5 are left as a binary. Everything on record about this orbit is numerical, and the orbit is
chaotic: by the time of the break-up a small error has grown by a factor of order $10^9$ (a non-rigorous
estimate), so an ordinary numerical integration cannot settle the question.

This repository contains a **proof with rigorous error bounds**, carried out by computer, of the following.

> **Theorem.** The solution exists for all $t \ge 0$ and no two bodies ever collide. For all $t \ge 64$
>
> $$\Bigl| q_1(t) - \tfrac{4 q_2(t) + 5 q_3(t)}{9} \Bigr|  \ge 14.026198 + 2.147636\thinspace (t - 64), \qquad 0.005844  \le |q_2(t) - q_3(t)|  \le 1.123100 .$$
>
> So the distance from the mass 3 to the centre of mass of the other two tends to infinity, while the
> masses 4 and 5 stay within distance 1.1231 of each other for ever.

Along the way the proof shows that on $0 \le t \le 64$ the closest approach of the masses 4 and 5 (near
$t = 15.83$) lies between $0.000404339$ and $0.000413857$, and that the state at $t = 64$ is known to about
$3\cdot10^{-19}$.

![Orbits and the two distances of the theorem](figures/orbit.png)

*The curves are drawn from an ordinary (non-rigorous) numerical integration, for illustration; the dashed
bounds in the shaded region $t \ge 64$ are the proved ones.*

## Status

This is a computer-assisted proof. Its correctness rests on the mathematics in [PROOF.md](PROOF.md) and on
about 900 lines of Python in which every bound is computed with exact integer arithmetic. It has **not been
peer reviewed or formally verified**, and the programs and the write-up were produced with substantial help
from an AI assistant (Anthropic's Claude). The rigorous cross-checks listed below all pass (the floating-point check is illustrative only), but please treat the
result as a claim to be checked, and open an issue if you find a gap. No earlier rigorous proof seems to be
on record (the references below are numerical); the literature search behind that statement was not
exhaustive.

## Check it yourself

```
python3 prove.py
```

Python 3.8 or later, standard library only, about 6 minutes on one core. The run prints its progress and
ends with (full output: [results/proof_output.txt](results/proof_output.txt))

```
THEOREM VERIFIED.  The Pythagorean orbit has no collision for t >= 0, and for all t >= 64:
    |q1 - (4 q2 + 5 q3)/9|  >=  14.026198 + 2.147636 (t - 64)      (the mass 3 escapes)
    0.005844  <=  |q2 - q3|  <=  1.123100                    (the masses 4 and 5 stay together)
    |q1 - q2|, |q1 - q3|  >=  13.381753 + 2.147636 (t - 64)
    binary energy per reduced mass  h(t) = |r'|^2/2 - 9/|r|  in  [-8.275737, -8.013540]
```

The exit status is 0 only if every hypothesis was verified.

## How the proof works

1. **Exact arithmetic.** Every number is a *ball*: an integer centre and an integer radius in units of
   $2^{-256}$. Each operation returns a ball that contains all possible exact results, so the final balls
   contain the true values. Floating point is used only to choose step sizes and frames, never in a bound.
2. **Validated integration up to $T = 64$.** The equations are reduced to an 8-dimensional system. One step
   consists of: a Picard-type argument showing that the solution exists on the whole step and stays in an
   explicit box where no two bodies meet; a Taylor expansion of order 28 with a rigorous remainder; and a
   bound on the derivative of the flow, which carries the accumulated uncertainty to the next step. The
   uncertainty set is a zonotope (Kühn's method), which a linear map transports exactly; this is what keeps
   the enclosure from blowing up through 10539 steps and the close approaches.
3. **An escape lemma.** Elementary differential inequalities show: if at some time the mass 3 is far enough
   and receding fast enough, and the pair (4, 5) is bound with nonzero angular momentum, then this stays so
   for ever, with explicit constants. Its hypotheses are checked on the box at $T = 64$, with a wide margin.

All statements and proofs are in [PROOF.md](PROOF.md), with a table saying where each one is implemented.

## Results in numbers

The state at $T = 64$, with $r = q_3 - q_2$ (centre $\pm$ radius, from `results/proof_output.txt`):

```
r_x    = -0.474075247398116550514438 +- 4.386e-20        r'_x   =  4.215776951528279232027733 +- 3.289e-19
r_y    =  0.194905447802726604593610 +- 1.116e-20        r'_y   = -1.026938909615924955980515 +- 1.328e-19
q1_x   =  3.454675694263464459574495 +- 5.654e-21        q1'_x  =  0.606680984768511080525476 +- 1.357e-21
q1_y   =  9.936207638706357175640695 +- 1.204e-20        q1'_y  =  1.798758068137956619275386 +- 2.942e-21
```

Smallest mutual distances on $[0, 64]$:

```
0.000404339 <= min |q2 - q3| <= 0.000413857
0.457930108 <= min |q1 - q2| <= 0.472959164
0.069430867 <= min |q1 - q3| <= 0.071322181
```

Enclosures at 67 intermediate times are in [results/enclosures.json](results/enclosures.json), and as exact
integers in `results/boxes_fixed_point.json`.

## Cross-checks

None of these is part of the proof; they are evidence that the program does what PROOF.md says.

| check | result |
|---|---|
| `tests/unit_tests.py`: every ball operation against exact rational arithmetic (about 490 000 cases); the derivative series against finite differences; inclusion over boxes; merging of generators | all pass |
| `tests/test_lagrange.py`: Lagrange's rotating-triangle solution, known in closed form, for the same masses | the exact solution lies inside the enclosures |
| `tests/independent_decimal.py`: an independent 80-digit integration (other coordinates, other arithmetic, no shared code), compared by `tests/check_independent.py` | inside all 67 enclosures; at $t = 64$ it agrees with the centre of the box to about $10^{-26}$ |
| `tests/second_run.py`: a second validated run with other parameters (320-bit numbers, order 22, another merging rule) | its enclosures intersect those of the main run at all 67 times; same verdict |
| `independent_check/orbit_check.py`: a plain 64-bit floating-point run (scipy DOP853), written by Claude and reviewed by Abdulaziz Alsahali | shows the ejection; 7 of 9 checks inside the proved bounds, the 2 misses come from float error amplified by chaos (see the script output) |
| conservation of energy | the enclosure of the energy at $T = 64$ contains $-769/60$, with radius $7\cdot10^{-18}$ |

To run them:

```
python3 tests/unit_tests.py
pip install mpmath && python3 tests/test_lagrange.py
python3 tests/independent_decimal.py 64 0.125 > independent.txt
python3 tests/check_independent.py results/boxes_fixed_point.json independent.txt
python3 tests/second_run.py results/boxes_fixed_point.json
```

## Files

| file | content |
|---|---|
| `prove.py` | runs the proof and prints the verdict |
| `pythagorean.py` | ball arithmetic, Taylor coefficients, enclosures, zonotopes, the escape criterion |
| `PROOF.md` | the mathematics: statements, proofs, and where each is implemented |
| `results/` | output of `prove.py` |
| `tests/` | the cross-checks above, and `taylor_quad.c`, a fast non-rigorous integrator used for the figure |
| `figures/` | the figure and the script that draws it |

## References

* C. Burrau, *Numerische Berechnung eines Spezialfalles des Dreikörperproblems*, Astronomische Nachrichten 195 (1913), No. 4662, 113. (Burrau traces the question to a conversation with E. Meissel in 1893.)
* V. Szebehely and C. F. Peters, *Complete solution of a general problem of three bodies*, Astronomical Journal 72 (1967), 876.
* S. J. Aarseth, J. P. Anosova, V. V. Orlov and V. G. Szebehely, *Global chaoticity in the Pythagorean three-body problem*, Celestial Mechanics and Dynamical Astronomy 58 (1994), 1–16.
* E. M. Standish, *Sufficient conditions for escape in the three-body problem*, Celestial Mechanics 4 (1971), 44. (The lemma used here is of the same kind; it is proved from scratch in PROOF.md.)
* R. E. Moore, *Interval Analysis*, Prentice-Hall, 1966.
* R. J. Lohner, *Enclosing the solutions of ordinary initial and boundary value problems*, in: E. Kaucher, U. Kulisch and Ch. Ullrich (eds.), Computerarithmetic: Scientific Computation and Programming Languages, Wiley-Teubner, Stuttgart, 1987, 255–286.
* W. Kühn, *Rigorously computed orbits of dynamical systems without the wrapping effect*, Computing 61 (1998), 47–67.
* N. S. Nedialkov, K. R. Jackson and G. F. Corliss, *Validated solutions of initial value problems for ordinary differential equations*, Applied Mathematics and Computation 105 (1999), 21–68.
