# Phase 2 maths note 1 — what the range can tell, why probing helps, and the base observer (checks C4, C1)

Written 2026-11-24 for approach A + C (D43). Purpose: explain the maths **before** any Phase 2 code (rule 8).
Labels: **[Paper]** base paper; **[Derived]** our own algebra (re-check it); **[Example]** illustrative numbers
computed from simple geometry or from the paper's gains, not results. Numbers were computed with a short script
(the same formulas as below).

## 0. Summary in six lines

1. The range measures only the error **along** the line of sight; a **sideways** error changes it only to second
   order (1 m sideways at 4 m changes the range by 0.12 m).
2. Without probing, the follower cannot recover the sideways position: if neither vehicle accelerates, every
   rotation of the true relative trajectory gives exactly the same ranges. Sideways drift then grows like ½·a·t².
3. With probing, the **squared range** becomes a **linear** equation in the unknown relative position and
   velocity. The sideways components become identifiable if the probing acceleration **oscillates** in **both**
   sideways directions (a constant push, or a push in one direction only, is not enough).
4. The size of the information is about ρ·δ/d (probe radius × sideways error / distance). With the base paper's
   thrust limit, one probing cycle takes **2–4 s**, which is the same time scale on which the drift becomes large.
   So whether C pays off is a genuine question for the quick simulation.
5. C1: the base observer does **not** satisfy B1c's exponential-convergence assumption exactly: it converges
   exponentially only **to a small ball** (boundary layer), and its adaptive gain never decreases. The fix is a
   dwell-time theorem with an additive term (the form Li 2026 uses). Its decay time constant with the paper's gains
   is 0.81 s (follower 2) and 0.20 s (follower 3).
6. Design consequences: freeze the adaptive gain during gaps; estimator during the gap = prediction + range
   regression over a sliding window; probing = small circle around the line of sight, switched on by the sideways
   uncertainty.

## 1. Set-up

From Section III of the paper draft ([Paper] eqs. (1)–(5) of the base paper):

| Symbol | Meaning | Shape | Units |
|---|---|---|---|
| $r = {}^vq_{ij}$ | leader marker centre relative to the follower (virtual frame, axes parallel to inertial) | (3,) | m |
| $v = v_{ij}$ | relative velocity $v_i - v_j$ | (3,) | m/s |
| $a_i$ | leader acceleration, unknown, $\|a_i\|\le\zeta$ | (3,) | m/s² |
| $a_j$ | follower acceleration $=\dot v_j = ge_3-\mu_j/m_j$, **known** to the follower (IMU / own command) | (3,) | m/s² |
| $d = \|r\|$ | UWB range (noise ignored until §5) | scalar | m |
| $\ell = r/\|r\|$ | unit line-of-sight vector | (3,) | — |

$$\dot r = v,\qquad \dot v = a_i - a_j .$$

With the ideal features, $r = x^*(e+s^*)$, so everything below can be written in the paper's feature
coordinates too. During a gap the camera gives nothing; at the start of the gap the follower has a good estimate
$\hat r(t_0)$, $\hat v(t_0)$ from the camera and observer.

## 2. What the range tells, and what it does not (C4)

**[Derived]** The derivative of $d=\|r\|$ with respect to $r$ is $\ell^T$. For a small error $\delta r$ in the
estimate,
$$\delta d \approx \ell^T\delta r .$$
Split $\delta r$ into a part along the line of sight, $\delta_\parallel=\ell^T\delta r$, and a sideways part
$\delta_\perp$ (2-D, perpendicular to $\ell$). Then, exactly,
$$d(r+\delta r) = \sqrt{(d+\delta_\parallel)^2 + \|\delta_\perp\|^2}
\approx d + \delta_\parallel + \frac{\|\delta_\perp\|^2}{2d}.$$
Along-the-line errors appear one-to-one; sideways errors only through the small square term.

**[Example]** leader 4 m ahead:

| Error | Range change |
|---|---|
| 0.25 m along | 0.25 m |
| 1.00 m along | 1.00 m |
| 0.25 m sideways | 0.008 m |
| 0.50 m sideways | 0.031 m |
| 1.00 m sideways | 0.123 m |
| 2.00 m sideways | 0.472 m |

A sideways error below about 1 m is lost in UWB noise, and even then the range cannot tell **which side** (the
square term has no sign).

## 3. Why the direction is lost when the follower does not probe

**[Derived] Rotation argument.** Take any rotation matrix $Q$ (a fixed rotation about any axis through the
follower). If $r(t)$ is a possible relative trajectory, consider $r'(t) = Qr(t)$. It gives the same ranges,
$\|Qr\|=\|r\|$. Is it also a possible trajectory? It needs
$\ddot r' = Q(a_i-a_j) = a_i' - a_j$, i.e. a leader acceleration
$$a_i' = Qa_i + (I-Q)a_j .$$
- If the follower does not accelerate ($a_j=0$), then $a_i'=Qa_i$ has the same size as $a_i$: perfectly
  allowed. **The follower cannot tell $r$ from any rotated $Qr$.** Steady formation flight is this case.
- If the follower accelerates, the rotated trajectory needs the extra leader acceleration $(I-Q)a_j$. If that
  would exceed what the leader can do, the rotated hypothesis is ruled out. **The follower's own (known)
  acceleration is what removes the ambiguity.** This is the root idea of probing.

**What remains without probing: drift.** The sideways estimate can only be propagated by the model. If the leader
accelerates by up to $a$ sideways, the sideways error can reach
$\|\delta_\perp(t)\| \le \|\delta_\perp(t_0)\| + \|\delta v_\perp(t_0)\|\,t + \tfrac12 a t^2$
($t$ = time since the leader disappeared; the line of sight is treated as fixed over the gap, which holds while
the formation is roughly kept).

**[Example]** the ½·a·t² part alone:

| Leader acceleration $a$ | 0.5 s | 1 s | 2 s | 3 s |
|---|---|---|---|---|
| 0.5 m/s² | 0.06 m | 0.25 m | 1.00 m | 2.25 m |
| 1.0 m/s² | 0.12 m | 0.50 m | 2.00 m | 4.50 m |
| 2.0 m/s² | 0.25 m | 1.00 m | 4.00 m | 9.00 m |

The desired distance is 4 m, so gaps of 2–3 s with a turning leader are already critical. This is part A's honest
bound: the allowed gap length scales like $\sqrt{(\text{tolerated error})/a}$.

## 4. How probing makes the range informative

**[Derived] The squared-range equation.** Assume first that the leader does not accelerate during a short window
(its acceleration is treated as a disturbance later). With $\tau=t-t_0$ and the follower's known displacement
caused by its own acceleration,
$$D(\tau) = \int_0^\tau\!\!\int_0^s a_j\,dq\,ds \qquad (\text{from the IMU; no GPS needed}),$$
the relative position is $r(\tau) = r_0 + v_0\tau - D(\tau)$. Squaring the range:
$$d^2(\tau) - \|D(\tau)\|^2 \;=\; c_0 + 2c_1\tau + c_2\tau^2 \;-\; 2D(\tau)^T r_0 \;-\; 2\tau D(\tau)^T v_0,$$
with $c_0=\|r_0\|^2$, $c_1=r_0^Tv_0$, $c_2=\|v_0\|^2$. The left side is **measured**. The right side is
**linear** in the unknowns $\theta=[r_0;\,v_0;\,c_0;\,c_1;\,c_2]$ (9 numbers):
$$y(\tau) = \phi(\tau)^T\theta,\qquad \phi(\tau) = [-2D;\; -2\tau D;\; 1;\; 2\tau;\; \tau^2].$$
A linear regression is good news for the proof: there are standard results that a least-squares or gradient
estimator converges exponentially when the regressor $\phi$ is **persistently exciting**, and stays bounded under
a bounded disturbance (here, the leader's acceleration and the UWB noise).

**[Example] Which probing makes $\phi$ exciting?** Rank of the stacked regressor over a 2 s window (9 = all
unknowns identifiable as independent numbers):

| Follower motion during the window | Rank | Meaning |
|---|---|---|
| No acceleration (steady formation) | 3 of 9 | only $\|r_0\|$, $r_0^Tv_0$, $\|v_0\|$: the rotation ambiguity of §3 |
| Constant sideways acceleration | 4 of 9 | $D\propto\tau^2$ merges with the $c_2\tau^2$ term: almost nothing gained |
| Oscillating acceleration in **one** sideways axis | 5 of 9 | that axis identified, the other sideways axis still lost |
| Oscillating acceleration in **both** sideways axes (circle) | 7 of 9 | both sideways components of $r_0$, $v_0$ identified |

The remaining 2 unknowns are the along-the-line components; they are not separate columns of the regression, but
they are fixed by $c_0,c_1,c_2$, i.e. by the range itself (§2). So **range covers along the line, probing covers
sideways**: together they give the full relative position.

Rules that follow: probe with an **oscillating** acceleration, in **both** directions perpendicular to the line of
sight, e.g. a small **circle around the line of sight**.

## 5. How big the probe must be, and what it costs

**[Derived] Signal size.** With the probe displacement $D\perp\ell$ of size $\rho$ and a sideways error
$\delta$, the term $-2D^Tr$ changes $d^2$ by about $2\rho\delta$, i.e. the range by about $\rho\delta/d$.

**[Example]** at $d=4$ m:

| Probe radius ρ | δ = 0.5 m | δ = 1.0 m |
|---|---|---|
| 0.2 m | 0.025 m | 0.050 m |
| 0.3 m | 0.038 m | 0.075 m |
| 0.5 m | 0.063 m | 0.125 m |

These are small compared with UWB noise of order 0.1 m (to be fixed from a datasheet or C1's figures, check), so
the estimator must **average many range samples** (noise falls like $1/\sqrt N$; UWB typically gives tens of
samples per second).

**[Example] Thrust budget.** A circle of radius $\rho$ at angular rate $\omega$ needs an acceleration $\rho\omega^2$,
i.e. a thrust $m_j\rho\omega^2$, which must fit in the share of $\beta_j$ left over by formation keeping.
Follower 2 ($m=1.3$ kg, $\beta=5$ N):

| Share of β for probing | ρ = 0.2 m | ρ = 0.3 m | ρ = 0.5 m |
|---|---|---|---|
| 30 % | period ≥ 2.6 s | ≥ 3.2 s | ≥ 4.1 s |
| 50 % | period ≥ 2.0 s | ≥ 2.5 s | ≥ 3.2 s |

**The key trade-off.** One probing cycle takes 2–4 s, and the drift of §3 becomes large on the same time scale.
Larger ρ gives more information but more formation error (the probe **is** a formation error of size ρ) and a
slower cycle. Whether probing wins against the drift depends on the leader's acceleration, the UWB noise and the
thrust share. **This is exactly what the quick simulation must answer before we invest in the proof of H4.**

Two further error sources for $D$ (to model in the simulation):
- IMU accelerometer bias $b$ gives an error $\tfrac12 b\tau^2$ in $D$; over a 2–3 s window this must stay well
  below ρ.
- The leader's own acceleration during the window biases the regression by about $\tfrac12 a\tau^2$: a short
  window reduces this bias but also reduces excitation. A sliding window (or forgetting factor) balances the two.

## 6. Check C1 — does the base observer fit the B1c dwell-time template?

B1c's theorem (F1) needs, while the target is visible, a Lyapunov function $W$ with
$c_1\|x\|^2\le W\le c_2\|x\|^2$ and $\dot W\le-\lambda_s W$: **exponential** convergence of the estimation error.

**[Paper]** The base observer's Lyapunov function is
$L_o=\tfrac12\|\tilde e\|^2+\tfrac12\|\tilde v\|^2+\tfrac12\tilde\zeta^2$ with (eq. (9))
$$\dot L_o \le -\alpha\|\tilde e\|^2 - \frac{\kappa}{x^*}\|\tilde v\|^2 + \frac{2}{x^*}\tilde e^T\tilde v
= -\begin{bmatrix}\|\tilde e\|\\\|\tilde v\|\end{bmatrix}^T\!
\underbrace{\begin{bmatrix}\alpha & -1/x^*\\ -1/x^* & \kappa/x^*\end{bmatrix}}_{M}
\begin{bmatrix}\|\tilde e\|\\\|\tilde v\|\end{bmatrix}\quad(\text{worst case of the cross term}),$$
positive definite iff $\alpha\kappa>1/x^*$ (Theorem 1).

**[Derived] Three gaps between this and B1c's assumption:**

1. **The adaptive gain error $\tilde\zeta$ has no decay term.** $\dot L_o$ contains no $-\tilde\zeta^2$, so the
   full state $(\tilde e,\tilde v,\tilde\zeta)$ does not converge exponentially; only $(\tilde e,\tilde v)$ does,
   and only once $\hat\zeta\ge\zeta$ (the gain has adapted above the leader's acceleration bound).
2. **Boundary layer.** The inequality (9) uses $\tilde v^T(\dot v_i-\hat\zeta\,\mathrm{sign}(\cdot))\le 0$, which
   holds only outside the layer $|\rho|<\epsilon$. Inside it, the error is not driven to zero, so the result is
   **exponential convergence to a small ball**: $W(t)\le e^{-\lambda_s t}W(0) + b_\epsilon$. Our Phase 1 tests
   already saw this (observer errors go to a small neighbourhood, not to zero; ambiguity A5).
3. **The adaptive gain never decreases.** $\dot{\hat\zeta}=x^*\|\rho\|=\|\tilde v\|\ge0$. With noisy
   measurements, $\hat\zeta$ creeps upward forever ("parameter drift").

**[Example] Decay rates with the paper's gains** ($x^*=4$): the error norm decays at rate $\lambda_{\min}(M)$:

| Follower | α | κ | Check ακ > 1/x* | λ_min(M) | Time constant |
|---|---|---|---|---|---|
| 2 (pair 12) | 5 | 5 | 25 > 0.25 | 1.23 /s | 0.81 s |
| 3 (pair 13) | 5 | 55 | 275 > 0.25 | 4.99 /s | 0.20 s |

So after the leader reappears, follower 2's observer needs a few × 0.8 s to recover, follower 3's a few × 0.2 s.
This sets the **minimum visible time** in the dwell-time condition.

**Answer to C1.** Not exactly; but the template still works in a modified form. Use the "exponential to a ball"
property $W\le e^{-\lambda_s t}W(0)+b_\epsilon$ in the visible mode. The constant $b_\epsilon$ then enters the
dwell-time recursion as an **additive term**, which is the form of the generalised average-dwell-time theorem in
Li 2026 (B4, additive jump $c$). The result is an ultimate bound that cannot be smaller than what $b_\epsilon$ and
one gap's drift allow, which is the honest result anyway.

## 7. Consequences for the Phase 2 design (to confirm before coding)

| Item | Proposal | Label |
|---|---|---|
| Adaptive gain $\hat\zeta$ during a gap | **Freeze** it (the update needs $\dot e$, which does not exist during a gap); avoids drift | [Eng] |
| Estimator while visible | Base observer unchanged | [Paper] |
| Estimator while hidden | Prediction with the follower's known acceleration + range regression of §4 over a sliding window, started from the last camera estimate | [Ours] |
| Re-acquisition | Reset $\hat e$ to the camera value; $\hat v$ continues; the jump enters the theorem as in Li 2026 | [Ours] |
| Probing pattern | Small circle around the line of sight (both sideways axes, oscillating) | [Ours] |
| Probing trigger | Switch on when the predicted sideways uncertainty passes a threshold; off when the leader is visible | [Ours] |
| Thrust sharing | Probe acceleration $\le$ a fixed share of $\beta_j$; formation controller gets the rest | [Ours] |
| Leader for evaluation | Manoeuvring (turns, speed changes) with a known acceleration bound, not the paper's constant velocity (F10) | [Eng] |

**Open items** (logged under Open questions when Phase 2 starts):
- UWB noise level and rate, IMU bias: realistic values with sources (C1 paper gives UWB accuracy figures).
- Whether the theorem treats the line of sight as fixed during a gap (simpler) or rotating (general).
- Regression with known constraints ($c_0=\|r_0\|^2$ etc.) vs plain least squares.

## 8. What I need from you

1. Read §0, §2, §3 and §5 carefully: they decide whether C is worth it.
2. Tell me anything that is unclear; I will add a worked example.
3. Confirm the design proposals in §7 (especially "freeze $\hat\zeta$ during gaps" and "circle around the line of
   sight"), then I build the quick simulation (frozen estimate / prediction / prediction + range / + probing,
   manoeuvring leader, gaps of 0.5–5 s).
