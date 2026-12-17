# The proof in detail

This file contains the mathematics behind `prove.py`. Section 9 lists where each statement is implemented.

Notation: $g(d) = d/|d|^3$ for $d \in \mathbb{R}^2\setminus\lbrace 0\rbrace$; a *box* is a product of compact intervals; for a
box $B$ and a function $f$, "$f(B)$" always means *some box that contains* $\lbrace f(x) : x \in B\rbrace$ (the one computed
by the program).

## 0. Statement

Masses $m_1 = 3$, $m_2 = 4$, $m_3 = 5$, $G = 1$, positions $q_i(t) \in \mathbb{R}^2$,

$$m_i \ddot q_i = \sum_{j \ne i} m_i m_j\thinspace  g(q_j - q_i), \qquad q_1(0) = (1,3), q_2(0) = (-2,-1), q_3(0) = (1,-1), \dot q_i(0) = 0 .$$

**Theorem.** The solution exists for all $t \ge 0$ and no two bodies ever collide. For all $t \ge 64$

$$\Bigl| q_1(t) - \tfrac{4 q_2(t) + 5 q_3(t)}{9} \Bigr|  \ge 14.026198 + 2.147636\thinspace (t - 64), \qquad 0.005844  \le |q_2(t) - q_3(t)|  \le 1.123100 .$$

In particular the distance from the mass 3 to the centre of mass of the other two tends to infinity, and
$|q_2 - q_3|$ stays bounded.

The proof has two parts: a validated integration of the orbit on $[0, 64]$ (Sections 1 to 6), and a lemma that
turns the state at $T = 64$ into a statement about all later times (Section 7).

## 1. Reduction to a system in $\mathbb{R}^8$

The centre of mass and the total momentum are conserved, and both vanish at $t = 0$, so
$3 q_1 + 4 q_2 + 5 q_3 = 0$ for all $t$. Put

$$r = q_3 - q_2, \qquad q = q_1, \qquad R = q_1 - \tfrac{4 q_2 + 5 q_3}{9} = \tfrac43\thinspace  q_1 .$$

Then $q_2 = -\tfrac13 q - \tfrac59 r$, $q_3 = -\tfrac13 q + \tfrac49 r$, and the three mutual position vectors are

$$d_a = q_3 - q_2 = r, \qquad d_b = q_1 - q_2 = \tfrac{12 q + 5 r}{9} = R + \tfrac59 r, \qquad d_c = q_1 - q_3 = \tfrac{12 q - 4 r}{9} = R - \tfrac49 r .$$

The equations of motion become

$$\ddot r = -9\thinspace  g(d_a) - 3\thinspace  g(d_b) + 3\thinspace  g(d_c), \qquad \ddot q = -4\thinspace  g(d_b) - 5\thinspace  g(d_c) . \tag{1}$$

(Indeed $\ddot q_3 = -4 g(r) + 3 g(d_c)$ and $\ddot q_2 = 5 g(r) + 3 g(d_b)$.) We write (1) as $\dot x = f(x)$ for
$x = (r, q, \dot r, \dot q) \in \mathbb{R}^8$. The vector field $f$ is real-analytic on
$\Omega = \lbrace x : d_a \ne 0, d_b \ne 0, d_c \ne 0\rbrace$, and a collision is exactly a point outside $\Omega$.
The initial point is $x_0 = (3, 0, 1, 3, 0, 0, 0, 0)$. We write $\varphi_h$ for the time-$h$ map of the flow.

## 2. Arithmetic

All bounds are computed with Python integers, which are exact and unbounded. A *ball* is a pair of integers
$(c, \rho)$ with $\rho \ge 0$; it denotes the set of real numbers $\lbrace x : |2^{P} x - c| \le \rho\rbrace$, with $P = 256$.
The operations $+$, $-$, $\times$, multiplication and division by integers, $1/x$ and $\sqrt{x}$ (for balls of
positive numbers) are implemented so that *the result is a ball containing every possible exact result*; for
example

$$(c_1, \rho_1)\cdot(c_2,\rho_2) = \Bigl(\bigl\lfloor c_1 c_2 / 2^P \bigr\rfloor, \bigl\lfloor (|c_1|\rho_2 + \rho_1 (|c_2| + \rho_2))/2^P \bigr\rfloor + 2\Bigr),$$

because $xy - c_1c_2 = c_1 (y - c_2) + (x - c_1)\thinspace y$ in units of $2^{-2P}$ and the two floors lose less than one unit each.
Square roots use the exact integer square root. Consequently, if a quantity is computed from its inputs by
a finite sequence of these operations, running the same sequence on balls that contain the inputs gives a
ball that contains the quantity (the inclusion property of interval arithmetic).

Floating point is used only to *choose* things whose choice cannot affect validity (step sizes, the frames
used when merging generators, Section 5). No floating-point number enters a bound.

## 3. Taylor coefficients of the flow

For $x \in \Omega$ let $f^{[k]}(x)$ be the $k$-th Taylor coefficient at $s = 0$ of the solution through $x$:
$\varphi_s(x) = \sum_k f^{[k]}(x)\thinspace  s^k$ for small $s$. They are computed by the classical recurrences of
automatic differentiation. Write the solution as power series $r(t) = \sum_k r_k t^k$, and so on. For each
pair $p \in \lbrace a, b, c\rbrace$ let $s_p = |d_p|^2$ and $u_p = s_p^{-3/2}$, so that $g(d_p) = d_p u_p$. Products of series
are Cauchy products, and $u = s^{-3/2}$ satisfies $s\thinspace u' = -\tfrac32 s' u$, which gives

$$u_0 = s_0^{-3/2}, \qquad u_k = -\frac{1}{2 k s_0} \sum_{j=1}^{k} (2k + j)\thinspace  s_j\thinspace  u_{k-j} \quad (k \ge 1).$$

Equation (1) then gives $r_{k+1} = \dot r_k/(k+1)$ and $\dot r_{k+1} = (\ddot r)_k/(k+1)$, likewise for $q$, where
$(\ddot r)_k$ and $(\ddot q)_k$ are the linear combinations (1) of the coefficients of $d_p u_p$.

The derivative $D f^{[k]}(x)$ (an $8 \times 8$ matrix) is obtained by differentiating these recurrences with
respect to each initial coordinate: $\partial s = 2\thinspace  d\cdot\partial d$, $\partial u = -\tfrac32\thinspace  s^{-5/2}\thinspace  \partial s$ (the series
$s^{-5/2}$ has the analogous recurrence with $2k + 3j$ in place of $2k + j$), $\partial(d u) = \partial d\thinspace  u + d\thinspace  \partial u$, and
the linear relations are differentiated term by term, starting from $\partial x(0) = I$.

The program evaluates all of this in ball arithmetic, with the coefficients scaled as $f^{[k]}(x)\thinspace  h^k$ for
the step $h$ in use. By the inclusion property, for a box $B \subset \Omega$ it returns balls that contain
$f^{[k]}(x) h^k$ and $D f^{[k]}(x) h^k$ for every $x \in B$; it stops if it cannot show that $s_p > 0$ on $B$.

## 4. One step of the flow

**Lemma 1 (existence, rough enclosure).** Let $X \subset B \subset \Omega$ be boxes and $h > 0$. If

$$Y := X + [0, h]\cdot f(B)  \subset B ,$$

then for every $x_0 \in X$ the solution with $x(0) = x_0$ exists on $[0, h]$ and $x(t) \in Y$ for all $t \in [0,h]$.
In particular no collision occurs on $[0, h]$.

*Proof.* $f$ is Lipschitz on the compact set $B \subset \Omega$. Define $x^0(t) \equiv x_0$ and
$x^{n+1}(t) = x_0 + \int_0^t f(x^n(s))\thinspace ds$. If $x^n$ takes values in $B$, then $\frac1t\int_0^t f(x^n(s))\thinspace ds$ lies
in the closed convex set $f(B)$, so $x^{n+1}(t) \in X + [0,h] f(B) = Y \subset B$. Hence all iterates stay in $B$,
and they converge uniformly on $[0,h]$ to the solution (Picard–Lindelöf), which therefore lies in the closed set
$Y$. $\square$

**Lemma 2 (derivative of the flow, rough enclosure).** In the situation of Lemma 1, let
$V(t) = \partial x(t)/\partial x_0$, that is $V' = Df(x(t))\thinspace V$, $V(0) = I$. Let $\mathcal{D}$ be a matrix of intervals
containing $Df(x)$ for all $x \in Y$, and $W$ a matrix of intervals with

$$I + [0, h]\cdot \mathcal{D}\thinspace  W  \subset W .$$

Then $V(t) \in I + [0,h]\cdot\mathcal{D}\thinspace W \subset W$ for all $t \in [0, h]$ and all $x_0 \in X$.

*Proof.* The same argument for the linear equation: $V^0 \equiv I \in W$, and
$V^{n+1}(t) = I + \int_0^t Df(x(s)) V^n(s)\thinspace ds \in I + [0,h]\thinspace \mathcal{D} W \subset W$; the iterates converge
uniformly to $V$. $\square$

**Lemma 3 (Taylor expansion with remainder).** In the situation of Lemmas 1 and 2 let $c \in X$ and let
$p, m \ge 0$ be integers. Then

$$\varphi_h(c) \in y := \sum_{k=0}^{p} f^{[k]}(c)\thinspace h^k + f^{[p+1]}(Y)\thinspace h^{p+1}, \qquad
D\varphi_h(z) \in J := \sum_{k=0}^{m} Df^{[k]}(X)\thinspace h^k + \bigl(Df^{[m+1]}(Y)\thinspace h^{m+1}\bigr)\thinspace  W \quad\text{for all } z \in X,$$

and for every $z \in X$ there is a matrix $J_z \in J$ with $\varphi_h(z) - \varphi_h(c) = J_z\thinspace (z - c)$.

*Proof.* Each component $t \mapsto x_i(t)$ of the solution through $c$ is smooth on $[0,h]$, so by Taylor's
formula $x_i(h) = \sum_{k \le p} x_i^{[k]}(0) h^k + x_i^{[p+1]}(\xi_i) h^{p+1}$ for some $\xi_i \in (0,h)$, where
$x^{[k]}(\xi)$ is the $k$-th Taylor coefficient at time $\xi$. Since the solution is its own time shift,
$x^{[k]}(\xi) = f^{[k]}(x(\xi))$, and $x(\xi_i) \in Y$ by Lemma 1. This is the first inclusion.
For the second, $\varphi_{\xi + s}(z) = \varphi_s(\varphi_\xi(z))$ gives $V(\xi + s) = D\varphi_s(x(\xi))\thinspace V(\xi)$, and
$D\varphi_s(x) = \sum_k Df^{[k]}(x) s^k$ for small $s$ (the flow is analytic), so the $k$-th Taylor coefficient of
$V$ at time $\xi$ is $Df^{[k]}(x(\xi))\thinspace V(\xi)$. Apply Taylor's formula to each entry $V_{ij}$, with
$x(\xi_{ij}) \in Y$ and $V(\xi_{ij}) \in W$ (Lemma 2), and $V^{[k]}(0) = Df^{[k]}(z)$ with $z \in X$.
The last statement is the mean value theorem applied to each component of $\varphi_h$ on the segment from $c$
to $z$, which lies in the box $X$; the row $i$ of $J_z$ is the gradient of $(\varphi_h)_i$ at a point of that
segment. $\square$

## 5. Propagating a set: zonotopes

A box is a poor description of the image of a box under a rotation or a shear, and the loss, repeated at every
step, grows exponentially (the *wrapping effect*); for this orbit it destroys the enclosure well before
$t = 64$. Following Kühn, sets are therefore represented as **zonotopes**

$$S = \Bigl\lbrace  c + \sum_{j} \xi_j\thinspace  g_j  : |\xi_j| \le 1 \Bigr\rbrace , \qquad c \in \mathbb{R}^8, g_j \in \mathbb{R}^8 \text{ (generators)},$$

whose linear images are again zonotopes, exactly. The box of $S$ is $X = c + \prod_i [-\rho_i, \rho_i]$ with
$\rho_i = \sum_j |(g_j)_i|$.

**Lemma 4 (one step for a zonotope).** Let $S$ be a zonotope with box $X$, and let $y$, $J$ be as in Lemma 3
for the point $c$ and the box $X$. Let $\hat y$, $\hat J$ be the centres of $y$, $J$ and $\mathrm{rad}$ their radii. Then

$$\varphi_h(S) \subset \Bigl\lbrace  \hat y + \sum_j \xi_j\thinspace  \hat J g_j + \sum_{i=1}^{8} \eta_i\thinspace  \varepsilon_i\thinspace  e_i  : |\xi_j|, |\eta_i| \le 1 \Bigr\rbrace , \qquad
\varepsilon_i = \mathrm{rad}(y_i) + \sum_{k} \mathrm{rad}(J_{ik})\thinspace  \rho_k .$$

*Proof.* For $z = c + \sum_j \xi_j g_j \in S \subset X$, Lemma 3 gives
$\varphi_h(z) = \varphi_h(c) + \hat J (z - c) + (J_z - \hat J)(z - c)$ with $|(J_z - \hat J)_{ik}| \le \mathrm{rad}(J_{ik})$ and
$|(z - c)_k| \le \rho_k$, and $|\varphi_h(c)_i - \hat y_i| \le \mathrm{rad}(y_i)$. $\square$

The program stores the generators as exact fixed-point vectors; the products $\hat J g_j$ are rounded and the
rounding (less than one unit per generator and component) is added to $\varepsilon$. Each step thus adds up to
eight new generators $\varepsilon_i e_i$.

**Merging.** To keep the number of generators bounded, a group of generators $g_1, \dots, g_n$ is replaced from
time to time by eight. Let $Q$ be any $8 \times 8$ matrix (the program takes approximate principal axes of the
group, rounded to exact fixed-point numbers) and suppose $\epsilon := \Vert I - Q^{\mathsf T} Q\Vert _\infty < \tfrac12$,
which the program checks in integer arithmetic. Then $Q$ is invertible, $Q^{-1} = (I - E)^{-1} Q^{\mathsf T}$ with
$E = I - Q^{\mathsf T}Q$, and every entry of $Q^{-1} - Q^{\mathsf T}$ is at most
$\delta := \frac{\epsilon}{1 - \epsilon}\thinspace \Vert Q^{\mathsf T}\Vert _\infty$ in absolute value. For $z = \sum_j \xi_j g_j$ we get
$z = Q\thinspace (Q^{-1} z)$ with

$$|(Q^{-1} z)_i|  \le \sum_j \Bigl( |(Q^{\mathsf T} g_j)_i| + \delta\thinspace  \Vert g_j\Vert _1 \Bigr) =: \sigma_i ,$$

so the group is contained in the zonotope with the eight generators $\sigma_i\thinspace  Q e_i$. Merging is organised in
levels (eight blocks of one level are merged into one block of the next), so a given error is re-boxed only
a logarithmic number of times, and between merges it is transported exactly.

## 6. The validated integration

Start with $S_0 = \lbrace x_0\rbrace$, which is exactly representable, and $t_0 = 0$. Given a zonotope $S_n \ni x(t_n)$ with
box $X_n$, the program chooses a step $h_n$ (an exact multiple of $2^{-40}$) and

1. finds boxes $B_n$ and $Y_n$ with $Y_n = X_n + [0,h_n] f(B_n) \subset B_n$ (Lemma 1), and $W_n$ as in Lemma 2 with
   $\mathcal{D} = Df(Y_n)$ (note that $f = f^{[1]}$, so $h\thinspace Df(Y_n)$ is the first derivative coefficient of Section 3);
2. computes $y$ and $J$ of Lemma 3 with $p = 28$ and $m$ between 4 and 26;
3. takes for $S_{n+1}$ the zonotope of Lemma 4, merging generators as in Section 5.

If one of the inclusions cannot be verified, the step is repeated with a smaller $h_n$. By induction
$x(t_n) \in S_n$ for all $n$, the solution exists on $[0, t_n]$, and on $[t_n, t_{n+1}]$ it stays in $Y_n$, on which
the three squared distances are bounded below by positive numbers that the program records. The times
$t_{n+1} = t_n + h_n$ are exact, and the last step ends exactly at $T = 64$.

**Outcome** (file `results/proof_output.txt`): 10539 steps, the smallest of length $1.06\cdot10^{-7}$. The state at
$T = 64$ lies in the box (centre $\pm$ radius)

```
r_x    = -0.474075247398116550514438 +- 4.386e-20        r'_x   =  4.215776951528279232027733 +- 3.289e-19
r_y    =  0.194905447802726604593610 +- 1.116e-20        r'_y   = -1.026938909615924955980515 +- 1.328e-19
q1_x   =  3.454675694263464459574495 +- 5.654e-21        q1'_x  =  0.606680984768511080525476 +- 1.357e-21
q1_y   =  9.936207638706357175640695 +- 1.204e-20        q1'_y  =  1.798758068137956619275386 +- 2.942e-21
```

and the smallest mutual distances on $[0, 64]$ satisfy

```
0.000404339 <= min |q2 - q3| <= 0.000413857        (the closest approach, near t = 15.83)
0.457930108 <= min |q1 - q2| <= 0.472959164
0.069430867 <= min |q1 - q3| <= 0.071322181
```

(the lower bounds hold on the whole interval; the upper bounds are distances at particular step ends).

## 7. The escape lemma

Use the coordinates $r$ and $R = \tfrac43 q_1$ of Section 1. From (1),

$$\ddot r = -9\thinspace  g(r) + P, \quad P = 3\bigl[g(R - \tfrac49 r) - g(R + \tfrac59 r)\bigr], \qquad
\ddot R = -\tfrac{16}{3}\thinspace  g(R + \tfrac59 r) - \tfrac{20}{3}\thinspace  g(R - \tfrac49 r). \tag{2}$$

Let $\rho = |R|$, and let $h = \tfrac12 |\dot r|^2 - 9/|r|$ and $\ell = r_x \dot r_y - r_y \dot r_x$ be the energy and the
angular momentum of the pair $(4,5)$ per unit of reduced mass.

**Lemma 5.** Let $A > 0$, and suppose that at some time $T$ the solution satisfies

* (a) $D_0 := \rho - \tfrac59 A > 0$, $\dot\rho > 0$ and $F := \tfrac12 \dot\rho^2 - 12/D_0 > 0$. Put $v := \sqrt{2F}$ and
  $V := |\dot R(T)| + \dfrac{12}{v D_0}$;
* (b) with $\delta_h := \dfrac{12 A}{D_0^2}\Bigl(1 + \dfrac{V}{2v}\Bigr)$: $h(T) + \delta_h < 0$ and
  $A^* := \dfrac{9}{|h(T) + \delta_h|} < A$;
* (c) with $\delta_\ell := \dfrac{3 A^2}{v D_0^2}$: $|\ell(T)| > \delta_\ell$. Put $\ell_* := |\ell(T)| - \delta_\ell$.

Then the solution exists for all $t \ge T$ without collision, and for all $t \ge T$

$$\rho(t) \ge \rho(T) + v\thinspace (t - T), \qquad \frac{\ell_*^2}{18} < |r(t)| \le A^*, \qquad
|q_1 - q_2|, |q_1 - q_3|  \ge D_0 + v\thinspace (t - T), \qquad |h(t) - h(T)| \le \delta_h .$$

*Proof.* Note first that $|r(T)| \le 9/|h(T)| \le A^* < A$, because $9/|r| = \tfrac12|\dot r|^2 - h \ge -h$.
Let $\mathcal{T}$ be the set of $t_1 \ge T$ such that the solution exists on $[T, t_1]$ and $|r| \le A$ there; it is an
interval containing $T$. Fix $t_1 \in \mathcal{T}$; Steps 1 to 5 concern the interval $[T, t_1]$. Put
$D(t) = \rho(t) - \tfrac59 A$.

*Step 1.* For $\sigma \in [-\tfrac49, \tfrac59]$ we have $|R + \sigma r| \ge \rho - \tfrac59 |r| \ge D$. In particular
$|q_1 - q_2| = |R + \tfrac59 r| \ge D$ and $|q_1 - q_3| = |R - \tfrac49 r| \ge D$.

*Step 2: $\rho$ increases.* While $D > 0$, (2) and Step 1 give $|\ddot R| \le (\tfrac{16}{3} + \tfrac{20}{3})/D^2 = 12/D^2$,
and

$$\ddot\rho = \frac{R\cdot\ddot R}{\rho} + \frac{|\dot R|^2\rho^2 - (R\cdot\dot R)^2}{\rho^3}  \ge -|\ddot R|  \ge -\frac{12}{D^2}.$$

Let $I \subset [T, t_1]$ be the largest interval starting at $T$ on which $\dot\rho > 0$. On $I$, $D \ge D_0 > 0$ and
$\frac{d}{dt}\bigl[\tfrac12\dot\rho^2 - 12/D\bigr] = \dot\rho\thinspace (\ddot\rho + 12/D^2) \ge 0$, so
$\tfrac12 \dot\rho^2 \ge F + 12/D > F$, that is $\dot\rho > v$. By continuity $I = [T, t_1]$. Hence
$\rho(t) \ge \rho(T) + v\thinspace (t-T)$ and $D(t) \ge D_0 + v\thinspace (t - T)$.

*Step 3.* $|\dot R(t)| \le |\dot R(T)| + \int_T^t 12/D^2 \le |\dot R(T)| + 12\int_0^\infty \frac{d\tau}{(D_0 + v\tau)^2} = V$.

*Step 4: the energy of the pair.* The derivative of $g$ is $Dg(x) = (I - 3\hat x \hat x^{\mathsf T})/|x|^3$, of norm
$2/|x|^3$. So if the segment from $x_1$ to $x_2$ lies in $\lbrace |x| \ge D\rbrace$, then

$$|g(x_1) - g(x_2)| \le \frac{2\thinspace |x_1 - x_2|}{D^3}, \qquad \Bigl|\frac{1}{|x_1|} - \frac{1}{|x_2|}\Bigr| \le \frac{|x_1 - x_2|}{D^2}. \tag{3}$$

Let $\mathcal{W}(r, R) = \dfrac{27/4}{|R - \frac49 r|} + \dfrac{27/5}{|R + \frac59 r|}$. Then $\nabla_r \mathcal{W} = P$ and
$\nabla_R \mathcal{W} = -\tfrac{27}{4}\thinspace  g(R - \tfrac49 r) - \tfrac{27}{5}\thinspace  g(R + \tfrac59 r)$. Since $\dot h = \dot r\cdot P$,

$$\frac{d}{dt}\Bigl[h - \mathcal{W}(r,R) + \mathcal{W}(0,R)\Bigr] = -\bigl(\nabla_R\mathcal{W}(r,R) - \nabla_R\mathcal{W}(0,R)\bigr)\cdot\dot R .$$

By Step 1 and (3),
$|\nabla_R\mathcal{W}(r,R) - \nabla_R\mathcal{W}(0,R)| \le \tfrac{27}{4}\cdot\tfrac{2}{D^3}\cdot\tfrac49|r| + \tfrac{27}{5}\cdot\tfrac{2}{D^3}\cdot\tfrac59|r| = 12|r|/D^3$
and $|\mathcal{W}(r,R) - \mathcal{W}(0,R)| \le 3|r|/D^2 + 3|r|/D^2 = 6|r|/D^2$. With $|r| \le A$, Step 2 and Step 3,

$$|h(t) - h(T)| \le \frac{6A}{D(t)^2} + \frac{6A}{D_0^2} + 12 A V \int_0^\infty \frac{d\tau}{(D_0 + v\tau)^3}
\le \frac{12A}{D_0^2} + \frac{6AV}{vD_0^2} = \delta_h .$$

Hence $h(t) \le h(T) + \delta_h < 0$ and $|r(t)| \le 9/|h(t)| \le A^*$.

*Step 5: no collision in the pair.* $\dot\ell = r \times \ddot r = r \times P$ and, by (3), $|P| \le 3\cdot 2|r|/D^3$, so
$|\dot\ell| \le 6A^2/D^3$ and $|\ell(t) - \ell(T)| \le 6A^2\int_0^\infty (D_0 + v\tau)^{-3}d\tau = \delta_\ell$. Thus
$|\ell(t)| \ge \ell_* > 0$. Since $h(t) < 0$, $\ell^2 \le |r|^2|\dot r|^2 = 2|r|^2\thinspace (h + 9/|r|) < 18\thinspace |r|$, so
$|r(t)| > \ell_*^2/18$.

*Step 6: $\sup\mathcal{T} = \infty$.* Suppose $t^* := \sup\mathcal{T} < \infty$. On $[T, t^*)$ Steps 1 to 5 give
$\ell_*^2/18 < |r| \le A^*$, $|q_1 - q_2|, |q_1 - q_3| \ge D_0$, $|\dot R| \le V$, $|\dot r|^2 \le 18/|r| \le 324/\ell_*^2$ and
$\rho \le \rho(T) + V (t^* - T)$. So the solution stays in a compact subset of $\Omega$ and can be continued
beyond $t^*$, with $|r(t^*)| \le A^* < A$; by continuity $|r| \le A$ on a slightly longer interval, a contradiction.
Therefore the solution exists for all $t \ge T$, and Steps 1 to 5 hold on $[T, \infty)$. $\square$

## 8. Conclusion

Take $T = 64$ and $A = 29/25$. The quantities of Lemma 5 are evaluated in ball arithmetic on the box of
Section 6, so the balls below contain their values at the true state $x(64)$:

```
rho = |R|                = 14.02619811587643540147 +- 2.764e-20
d rho/dt                 =  2.53097424235527758827 +- 2.066e-20
|R'|                     =  2.53108405583978420407 +- 1.430e-20
|r|                      =  0.51257728566409065783 +- 5.481e-20
h = |r'|^2/2 - 9/|r|     = -8.14463837661323382904 +- 3.068e-18
ell = r x r'             = -0.33483157693511123996 +- 2.291e-19
D0 = rho - 5A/9          = 13.38175367143199095702 +- 2.764e-20
F = rhodot^2/2 - 12/D0   =  2.30617185432307545157 +- 3.816e-20
v = sqrt(2F)             =  2.14763677297771908475 +- 2.312e-20
V                        =  2.94863299367367909226 +- 1.740e-20
delta_h                  =  0.13109773369625568103 +- 1.081e-20
h + delta_h              = -8.01354064291697814801 +- 3.069e-18
A* = 9/|h + delta_h|     =  1.12309906457577340876 +- 4.386e-19        (A = 1.16)
delta_ell                =  0.01049664088401136631 +- 1.010e-20
```

All hypotheses (a), (b), (c) hold, with a wide margin: for instance (b) only needs $\delta_h < 0.386$, and (c)
needs $\delta_\ell < 0.334$. Lemma 5 gives, for $t \ge 64$: $\rho(t) \ge 14.026198 + 2.147636\thinspace (t - 64)$,
$0.005844 < \ell_*^2/18 < |r(t)| \le A^* < 1.123100$ (with $\ell_* > 0.324334$), and no collision. Together with
Section 6 (existence and no collision on $[0,64]$) this proves the Theorem. $\blacksquare$

For orientation: the osculating elements of the final pair at $t = 64$ are a semi-major axis
$9/(2|h|) \approx 0.55251$ and an eccentricity $\sqrt{1 + 2h\ell^2/81} \approx 0.98866$; by Lemma 5,
$h(t) \in [-8.275737, -8.013540]$ for all $t \ge 64$, so the semi-major axis stays in $[0.5437, 0.5616]$.

## 9. Where things are in the code

| statement | code (`pythagorean.py`) |
|---|---|
| ball arithmetic (Section 2) | `b_add`, `b_sub`, `b_mul`, `b_div_int`, `b_inv`, `b_sqrt`, `conv_raw`, `shift` |
| Taylor coefficients and their derivatives (Section 3) | `taylor` |
| Lemma 1 | `rough_enclosure` |
| Lemma 2 | `variational_enclosure` |
| Lemma 3 | `flow_step` |
| Lemma 4 | `Zonotope.advance` |
| merging (Section 5) | `merge_generators`, `frame_inverse_bound`, `Zonotope._push` |
| the integration loop (Section 6) | `integrate` (it only chooses the steps) |
| hypotheses of Lemma 5 (Section 8) | `escape_check` |
