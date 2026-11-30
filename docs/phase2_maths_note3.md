# Phase 2 maths note 3 — the real constants, and check C13 (does the base controller tolerate estimate errors?)

Written 2026-11-26, after the user confirmed the design of note 2 §7 (D48). Labels as in notes 1 and 2.
All numbers come from `scripts/phase2_constants.py` (output: `results/phase2_constants/constants.txt`), using the
paper's gains (`config/paper_case_study.yaml`) and our Phase 1 learned controller weights
(`results/phase1_5/weights_f2.npz`, `weights_f3.npz`).

## 0. Summary in seven lines

1. **Visible mode, sharper than note 1:** the base observer's error obeys ‖x(t)‖ ≤ e^(−λt)‖x(0)‖ + ζ/λ, **with no
   assumption on its adaptive gain**. λ = 1.23/s (follower 2) and 4.99/s (follower 3).
2. **Minimum visible time** (N2.9): 0.6–1.1 s for follower 2, 0.15–0.3 s for follower 3. There is no maximum
   hidden time.
3. The worst-case **ultimate bounds** from the recursion are valid but **loose** (crude norms). Tightening them is
   a proof task; the simulation will show the real sizes.
4. **C13, answered: yes, regionally.** Using the learned critic as a Lyapunov function, the formation error stays
   bounded, for starting errors up to about 9–10 m per axis.
5. **But the base controller is soft.** Even with **perfect** estimates, a leader accelerating at a m/s² leaves a
   steady formation error of **4.65·a m** (follower 2) or **7.16·a m** (follower 3) per axis.
6. A **velocity-estimate** error of 1 m/s shifts the formation by about **5 m** (follower 2) or **5.5 m**
   (follower 3). Note 2 already found the velocity estimate to be the weak point; this makes it critical.
7. The paper never saw this because its leader flies at constant velocity (F10). **Decision needed from you**
   (§4): how to handle the controller's softness in Phase 2 and 3.

## 1. Why everything can be done per axis

- The observer's error bound (§2.1) holds per axis (the leader acceleration bound gives $|a_{i,k}|\le\zeta$ per
  axis).
- The hidden estimator (note 2) is the same on each axis.
- The learned controller is per axis: D25 bases, and $\mu_k=-\beta\tanh(\xi_k(e_k,\hat v_k))$ with a per-axis tanh
  (A2). Gravity is compensated (D14), so the z axis behaves like x and y.
- The three axes have almost identical learned weights (±0.2 %), so axis 1 represents all three.

The 3-D bounds are at most √3 × the per-axis bounds.

## 2. Constants for the estimation theorem

### 2.1 Visible mode [Derived, from the paper's eqs. (6)–(7)]

Paper eq. (7): $\dot{\tilde e}=\tilde v/x^*-\alpha\tilde e$ and
$\dot{\tilde v}=\dot v_i-\bar\zeta+\tilde e/x^*-\kappa\tilde v/x^*$, where $\bar\zeta=\hat\zeta\,\mathrm{sat}(\rho,\epsilon)$
and $\rho=\tilde v/x^*$. Take $W=\tfrac12(\|\tilde e\|^2+\|\tilde v\|^2)$ **without** the adaptive term:

$$
\dot W=-\alpha\|\tilde e\|^2-\frac{\kappa}{x^*}\|\tilde v\|^2+\frac{2}{x^*}\tilde e^T\tilde v
+\tilde v^T\dot v_i-\hat\zeta\,\tilde v^T\mathrm{sat}(\tilde v/x^*,\epsilon).
$$

- The last term is never positive. $\mathrm{sat}$ keeps the sign of each component and $\hat\zeta\ge0$ (it only
  grows), so it can be dropped.
- With $\tilde v^T\dot v_i\le\zeta\|\tilde v\|$ and the matrix $M$ of note 1, $\dot W\le-\lambda\|x\|^2+\zeta\|x\|$,
  where $x=(\tilde e,\tilde v)$ and $\lambda=\lambda_{\min}(M)$.
- Hence $\tfrac{d}{dt}\|x\|\le-\lambda\|x\|+\zeta$, so

$$
\|x(t)\|\le e^{-\lambda t}\|x(0)\|+\zeta/\lambda .
\tag{N3.1}
$$

This removes two of note 1's three worries about check C1. We no longer need $\hat\zeta\ge\zeta$, and the
boundary layer no longer matters. The price: the ball ζ/λ ignores the help that the adaptive term gives.

| Follower | α, κ | λ (1/s) | Time constant | Ball ζ/λ for ζ = 0.5 / 1 |
|---|---|---|---|---|
| 2 | 5, 5 | 1.233 | 0.81 s | 0.41 / 0.81 |
| 3 | 5, 55 | 4.993 | 0.20 s | 0.10 / 0.20 |

### 2.2 Hidden mode, in the same coordinates

In $(\tilde e,\tilde v)$, with $\tilde e=\tilde r/x^*$:
- **Stage 1** transition matrix: $\Phi_1(\tau)=\begin{bmatrix}1&\tau/x^*\\0&1\end{bmatrix}$, so $p_1=\|\Phi_1(\tau_c)\|$.
- **Stage 2** error matrix: $\begin{bmatrix}-2\omega&1/x^*\\-x^*\omega^2&0\end{bmatrix}$; its overshoot
  $c_L=\sup_t\|e^{At}\|$ is computed numerically.

| ω (1/s) | $c_L$ | τ_c (ζ = 1, 15°) | $p_1$ | $c_Lp_1$ |
|---|---|---|---|---|
| 1 | 1.66 | 2.25 s | 1.32 | 2.19 |
| 2 | 3.03 | 1.89 s | 1.26 | 3.82 |

$c_L$ = 3.03 is large only because this norm mixes two scales (feature units and m/s). A weighted norm (a
Lyapunov matrix for stage 2) will shrink it. That is a tightening task, not a flaw in the design.

### 2.3 Minimum visible time (N2.9), $T^s_{\min}=\ln(c_Lp_1)/\lambda$

| Follower | ζ | θ | ω = 1 | ω = 2 |
|---|---|---|---|---|
| 2 | 0.5 | 5° / 15° | 0.62 / 0.69 s | 1.07 / 1.16 s |
| 2 | 1 | 5° / 15° | 0.59 / 0.63 s | 1.03 / 1.09 s |
| 3 | 0.5 | 5° / 15° | 0.15 / 0.17 s | 0.26 / 0.29 s |
| 3 | 1 | 5° / 15° | 0.15 / 0.16 s | 0.25 / 0.27 s |

**Interpretation.** Follower 2 must see the leader for about 1 s between hidden periods, follower 3 for about
0.3 s, and **the hidden periods may be of any length**. These are sufficient conditions, so the true requirement
is smaller.

### 2.4 Ultimate bounds: valid but loose

The recursion's fixed point gives worst-case estimation-error norms of 3–15 (in mixed units) for the cases above.
These are not useful sizes. Three reasons:
1. the mixed-scale norm (see $c_L$);
2. the recursion ignores that the position error is **reset** to the camera value at re-acquisition;
3. every worst case is stacked on every other.

Tightening, for the paper's theorem:
- a weighted norm for stage 2;
- carrying the reset;
- per-component bounds instead of one norm.

The **structure** of the result (minimum visible time only, bound independent of the hidden length) does not
depend on these constants.

## 3. Check C13: does the base controller tolerate a bounded estimate error?

### 3.1 What the paper proves [Paper, Sec. IV, Theorem 2]

Along the closed loop (30), the learned value function $V^{(n+1)}$ satisfies
$\dot V=\nabla V^TB\varepsilon_\mu-\delta^TQ\delta-U(\hat\mu)$, where $\varepsilon_\mu$ is the actor's
approximation error. It is negative if condition (31) holds. This is **nominal** stability:
- the state δ = (e, v̂) is the one the controller sees;
- the leader's acceleration enters only through the observer.

The paper gives no robustness margin to estimate errors. So check C13 cannot be answered from the paper; it must be
answered from the learned controller itself.

### 3.2 Our test [Derived; numerical]

Per axis, the true error dynamics with the learned policy are:

$$
\dot e=\frac{v}{x^*},\qquad \dot v=-\frac{\beta}{m}\tanh\big(\xi(e-\tilde e,\,v-\tilde v)\big)+a,\qquad
|\tilde e|\le\bar E,\ |\tilde v|\le\bar V,\ |a|\le\zeta,
$$

with ξ the learned actor (D25: degree 1 and 3 monomials). We use the learned critic $V(e,v)$ (degree 2 and 4) as a
Lyapunov candidate. On a grid we look for the worst-case $\dot V$ over all allowed disturbances, then find:
- the **inner set** $\{V\le c_{low}\}$, outside which $\dot V<0$: this gives the ultimate bound;
- the **outer set** $\{V\le c_{high}\}$, the region of attraction. Beyond it, the saturated input loses against the
  quadratic critic at very large velocities (≈11 m/s), so the result is **regional**, as expected for a
  saturated input.

### 3.3 Results (per axis)

Linearised controller, read off the learned weights: $\xi\approx0.2235\,e+0.280\,\hat v$ (follower 2),
$0.2235\,e+0.307\,\hat v$ (follower 3). Steady formation offset for constant disturbances **[Derived]**:

$$
\Delta r_{\text{formation}}\approx \tilde r+x^*\frac{w_v}{w_e}\tilde v+x^*\frac{m}{\beta\,w_e}\,a ,
$$

| Follower | Per 1 m/s of velocity-estimate error | Per 1 m/s² of leader acceleration |
|---|---|---|
| 2 | 5.0 m | 4.65 m |
| 3 | 5.5 m | 7.16 m |

Lyapunov level-set check, with perfect estimates (only the leader accelerates):

| Follower | ζ = 0.1 | ζ = 0.5 | ζ = 1 |
|---|---|---|---|
| 2 | ≤ 0.48 m | ≤ 2.60 m | ≤ 5.36 m |
| 3 | ≤ 0.76 m | ≤ 4.24 m | not certified (≈9 m) |

With the hidden-mode estimation errors of note 2 added, the certified bounds become 7–12 m or are not certified
at all; the region of attraction stays about 9–10 m per axis. (2026-11-30, E30: with note 2's velocity bound
corrected, the case 5°, ω = 2, ζ = 0.1 is no longer certified for either follower; no hidden-mode worst-case ball
is now certified for the paper's controller in the note 2 cases. `results/phase2_constants/constants.txt`.) These are conservative (level sets of V are
elongated ellipses), but the linearised numbers above show the order of magnitude is real.

### 3.4 Answer to C13

**Yes, regionally:** the base controller keeps the formation error bounded under bounded estimate errors and
leader accelerations, for starting errors up to about 9–10 m per axis. **But its gain is large.** The base
paper's controller (Q = 10 I, R = 8 I, β = 5) was designed and tested only for a constant-velocity leader. With a
manoeuvring leader, the formation error is dominated by the controller's softness, not by our estimator, unless
the leader is gentle (ζ ≲ 0.1 m/s²).

## 4. Decision: how to handle the soft controller

**Decided 2026-11-26 (D50): option (a) for the main results, plus one (b) experiment.**

| Option | What | Pro | Con |
|---|---|---|---|
| (a) Keep the base controller; gentle leader | Evaluate with ζ ≈ 0.05–0.2 m/s² (turns, speed changes); report estimation error and formation error **relative to the same controller with full visibility** | Faithful to the base paper (rule 1); our contribution (estimation during gaps) is measured cleanly | The formation-error numbers stay modest; a reviewer may ask about aggressive leaders |
| (b) Retrain a stiffer controller | Same algorithm (Alg. 3), larger Q or smaller R | Smaller formation error; same method | Deviates from the paper's parameters (logged [Eng]); more velocity-noise sensitivity |
| (c) Add leader-acceleration feedforward | Use the observer's ζ̄ (visible) or the predictor (hidden) in the controller | Removes the 4.65·a offset | Changes the controller structure: a second contribution, more proof work |

**My recommendation: (a) for the main results**, with (b) as one extra experiment if time allows. Our claim is
about the **estimate** during gaps (H5, H6), and (a) tests it without changing the base paper. In the paper's
evaluation section we would state the controller's sensitivity honestly.

## 5. What changes elsewhere

- Note 2 §5.2 updated to use (N3.1) and (N2.9) with $p_1$.
- Check C13 → answered (regional; large gain), pending your choice in §4.
- The velocity estimate matters even more than note 2 said. When we tune ω, weigh the velocity error first.
