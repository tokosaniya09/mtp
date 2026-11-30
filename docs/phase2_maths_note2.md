# Phase 2 maths note 2 — estimator with UWB range + direction, bias calibration, and the bound (D44, D45)

Written 2026-11-26. Purpose: explain the maths of our method **before** any Phase 2 code (rule 8). Builds on
`docs/phase2_maths_note.md` (note 1: range geometry, check C1).
Labels: **[Paper]** base paper; **[Ours]** our design; **[Derived]** our own algebra (re-check it); **[Eng]**
implementation choice; **[Example]** numbers from the formulas below with assumed values, not results. Numbers
were computed with a short script (same formulas; impulse-response integrals checked numerically).

## 0. Summary in eight lines

1. Range d and direction b together give a **position measurement** z = d·b of the leader. Its error is at most
   **distance × angle error + range noise** (Lemma 1). This does not depend on how long the leader is hidden.
2. While hidden, the estimator has **two stages**: pure prediction for the first τ_c seconds, then a simple
   observer that corrects the prediction with z. This is "prediction early, direction later" (D45).
3. Prediction error grows like ½·ζ·τ²; the observer's error stays below a fixed ball. The switch time τ_c is where
   they meet: **about 1.3–2.5 s** for our example numbers.
4. The worst-case position error of stage 2 is about **ζ/ω² + 1.27·(d·θ̄ + ν̄)** (ω = observer speed).
   Example (15°, d = 4 m, ζ = 1 m/s², ω = 2/s): 1.7 m. With 5°: 0.8 m. The quick study's simulated maxima
   (1.2 m and 0.44 m) lie below these worst-case bounds, as they should.
5. **The velocity estimate is the weak point**: a noisy direction gives a noisy velocity, and a turning
   leader adds 2ζ/ω (worst case ~1.2–3 m/s; corrected 2026-11-30, E30).
   This is a real trade-off in choosing ω, and it matters for the controller.
6. **Bias calibration** while visible has a one-line formula: bias ≈ camera direction × (average of UWB direction −
   camera direction) (cross product). It removes the constant bias; what is left is the noise.
7. **Theorem shape (estimation):** if every visible period is longer than a minimum T_s,min, the estimation error
   is ultimately bounded, with **no limit on the length of hidden periods**.
8. Open: carrying this to the **formation** error needs the base controller to tolerate a bounded estimate error
   (input-to-state stability under its input limit); new check C13.

## 1. Set-up

Same symbols as note 1 §1, plus the new ones:

| Symbol | Meaning | Shape | Units | Frame |
|---|---|---|---|---|
| $r={}^vq_{ij}$ | leader marker centre relative to the follower | (3,) | m | virtual (axes of $\mathcal F_e$) |
| $v=v_{ij}$ | relative velocity $v_i-v_j$ | (3,) | m/s | virtual |
| $a_i$ | leader acceleration, unknown, $\|a_i\|\le\zeta$ (Assumption 1) | (3,) | m/s² | virtual |
| $a_j$ | follower acceleration $ge_3-\mu_j/m_j$, known (IMU / own command) | (3,) | m/s² | virtual |
| $\ell=r/\|r\|$ | true line of sight | (3,) | — | virtual |
| $d$ | UWB range, eq. (8) of the paper draft: $d=\|r\|+\nu$, $\lvert\nu\rvert\le\bar\nu$ | scalar | m | — |
| $b$ | UWB direction, eq. (9): $b=R_j\exp(\mathrm{sk}(\phi_b+\phi_n))R_j^T\ell$ | (3,) unit | — | virtual |
| $\phi_b$ | direction bias (unknown, constant or slowly varying) | (3,) | rad | follower body |
| $\phi_n$ | direction noise, $\|\phi_n\|\le\bar\phi_n$ | (3,) | rad | follower body |
| $\hat\phi_b$, $\tilde\phi_b=\phi_b-\hat\phi_b$ | bias estimate and its error | (3,) | rad | body |
| $\theta$ | total angle error after bias correction, $\|\tilde\phi_b+\phi_n\|$ | scalar | rad | — |
| $\tau$ | time since the start of the current hidden interval | scalar | s | — |
| $\tau_c$ | switch time from stage 1 to stage 2 | scalar | s | — |
| $\omega$ | speed of the stage-2 observer (gains $L_1=2\omega$, $L_2=\omega^2$) | scalar | 1/s | — |

Dynamics (note 1): $\dot r=v,\ \dot v=a_i-a_j$. Link to the paper's coordinates: $r=x^*(e+s^*)$ (footnote 1 of
Section III), so $\tilde r=x^*\tilde e$.

## 2. The position measurement and its error

**[Ours]** The follower first removes its bias estimate from the direction, then multiplies by the range:

$$
b_c = R_j\exp(-\mathrm{sk}(\hat\phi_b))R_j^T\,b,\qquad z = d\,b_c .
\tag{N2.1}
$$

**Lemma 1 [Derived].** $z=r+w$ with $\|w\|\le\|r\|\,\theta+\bar\nu$, where $\theta$ is the rotation angle that
remains between $b_c$ and $\ell$; for small angles $\theta\approx\|\tilde\phi_b+\phi_n\|$.

*Proof.* $b_c$ is $\ell$ rotated by an angle $\theta$, and a unit vector rotated by $\theta$ moves by
$\|b_c-\ell\|=2\sin(\theta/2)\le\theta$. Then
$z-r=(\|r\|+\nu)b_c-\|r\|\ell=\|r\|(b_c-\ell)+\nu b_c$, so $\|z-r\|\le\|r\|\theta+|\nu|$. ∎

(The exact composition of the two rotations $\exp(-\mathrm{sk}(\hat\phi_b))\exp(\mathrm{sk}(\phi_b+\phi_n))$ is not
exactly $\exp(\mathrm{sk}(\tilde\phi_b+\phi_n))$; the difference is second order in the angles. To be bounded
properly in the paper.)

**[Example]** $\|r\|=4$ m, $\bar\nu=0.1$ m: θ = 15° (0.262 rad) gives $\bar w=1.15$ m; θ = 5° gives 0.45 m.
(2 sin(θ/2) and θ differ by less than 1 % up to 15°.)

This is the formal version of "d × tan θ" from our discussion: the size of **one reading's** mistake. It does not
assume anything about how the leader moves.

**Worked example 1 [Example]** (script `scripts/phase2_constants.py`, output in
`results/phase2_constants/constants.txt`). The leader is at the paper's desired offset $r=[4,1,1]^T$ m
($\|r\|=4.24$ m); the follower is level, so $R_j=I$.
- The UWB has a bias of 10° about the body z axis; this particular reading also has 3° of noise about the body y
  axis; the range reads 5 cm long.
- **Without calibration:** $z=[3.857,\,1.703,\,0.804]$ m. It is off by **0.74 m**; the angle left is 9.98°, and
  Lemma 1's bound gives 4.24 × 0.174 + 0.1 = 0.84 m ≥ 0.74 m ✓.
- **With a bias estimate of 9.5°** (close, not perfect): $z=[4.085,\,1.043,\,0.804]$ m. It is off by **0.22 m**;
  the angle left is 2.85° (mostly the 3° of noise); the bound gives 0.31 m ✓.

So one reading of a leader 4.24 m away is wrong by about distance × angle, and removing the bias shrinks that
from ~0.7 m to ~0.2 m.

## 3. Hidden mode: prediction first, then correction

### 3.1 Stage 1, pure prediction ($0\le\tau<\tau_c$) [Ours]

$$
\dot{\hat r}=\hat v,\qquad \dot{\hat v}=-a_j \qquad(\text{leader assumed to keep its velocity, }a_i\approx0)
\tag{N2.2}
$$

Errors $\tilde r=r-\hat r$, $\tilde v=v-\hat v$: $\dot{\tilde r}=\tilde v$, $\dot{\tilde v}=a_i$. Integrating
twice **[Derived]**:

$$
\|\tilde r(\tau)\|\le\|\tilde r_0\|+\tau\|\tilde v_0\|+\tfrac12\zeta\tau^2,\qquad
\|\tilde v(\tau)\|\le\|\tilde v_0\|+\zeta\tau .
\tag{N2.3}
$$

This is the "prediction drift": small at first, growing like τ².

### 3.2 Stage 2, correction with z ($\tau\ge\tau_c$) [Ours]

$$
\dot{\hat r}=\hat v+L_1(z-\hat r),\qquad \dot{\hat v}=-a_j+L_2(z-\hat r),\qquad L_1=2\omega,\ L_2=\omega^2 .
\tag{N2.4}
$$

With $z-\hat r=\tilde r+w$ **[Derived]**:

$$
\dot{\tilde r}=-L_1\tilde r+\tilde v-L_1w,\qquad \dot{\tilde v}=-L_2\tilde r+a_i-L_2w .
$$

This is a stable linear system (characteristic polynomial $(s+\omega)^2$, "critically damped") driven by two
bounded inputs: the leader's acceleration $a_i$ and the measurement error $w$. Each axis behaves the same way.
For bounded inputs, the worst-case gain of a stable linear system is the integral of the absolute value of its
impulse response. Computed **[Derived, checked numerically]**:

| From → to | Transfer function | Worst-case gain |
|---|---|---|
| $a_i\to\tilde r$ | $1/(s+\omega)^2$ | $1/\omega^2$ |
| $w\to\tilde r$ | $(2\omega s+\omega^2)/(s+\omega)^2$ | $1.27$ (for every ω) |
| $a_i\to\tilde v$ | $(s+2\omega)/(s+\omega)^2$ | $2/\omega$ (corrected 2026-11-30, E30; was $s/(s+\omega)^2$, $0.736/\omega$) |
| $w\to\tilde v$ | $\omega^2s/(s+\omega)^2$ | $0.736\,\omega$ |

So, after the transient from the error at $\tau_c$ has decayed (rate ω),

$$
\|\tilde r\|\lesssim B_r=\frac{\zeta}{\omega^2}+1.27\,\bar w,\qquad
\|\tilde v\|\lesssim B_v=\frac{2\zeta}{\omega}+0.736\,\omega\,\bar w,\qquad \bar w=\|r\|\theta+\bar\nu .
\tag{N2.5}
$$

(Per axis these are exact; for the 3-D norm a factor up to √3 may appear in a strict proof; to be tightened.)

**Neither bound contains τ**: this is why the error does not grow with the length of the hidden interval.

**[Example]** $\|r\|=4$ m, $\bar\nu=0.1$ m:

| θ (after correction) | ζ (m/s²) | ω (1/s) | $B_r$ (m) | $B_v$ (m/s), corrected (E30) | $B_v$ as first written |
|---|---|---|---|---|---|
| 15° | 1 | 1 | 2.46 | 2.84 | 1.58 |
| 15° | 1 | 2 | 1.71 | 2.69 | 2.06 |
| 15° | 1 | 3 | 1.57 | 3.20 | 2.78 |
| 5° | 1 | 1 | 1.57 | 2.33 | 1.07 |
| 5° | 1 | 2 | 0.82 | 1.66 | 1.03 |
| 5° | 1 | 3 | 0.68 | 1.66 | 1.24 |
| 5° | 0.5 | 2 | 0.70 | 1.16 | 0.84 |

What the table shows:
- **A faster observer (larger ω) tracks a turning leader better** (ζ/ω² shrinks) but passes more noise into the
  **velocity** ($\omega\bar w$ grows). The position error can never go below $1.27\bar w$ in the worst case.
- **The velocity estimate is the weak point.** Taking a velocity out of a noisy direction is like differentiating
  noise. The best ω for velocity is $\sqrt{2\zeta/(0.736\bar w)}$ (1.54/s for 15°), giving $B_v\approx2.6$ m/s
  (corrected, E30; first written as $\sqrt{\zeta/\bar w}$, 1.6 m/s). Better direction accuracy helps (5°:
  ~1.6 m/s); the leader-acceleration term $2\zeta/\omega$ is the other half (maths note 4, option C1).
- These are **worst cases** (noise that conspires against us at every instant). Random noise partly averages out;
  the quick study's maxima (1.19 m for 15°, 0.44 m for 5°, same distance and ζ) are below the bounds, as they
  should be.

**Refinement for later [Ours, optional]:** the range is much better than the direction (0.1 m vs ~1 m), so the
observer could use a higher gain **along** the line of sight than **across** it. This makes the gains time-varying
(the line of sight rotates), which complicates the proof; keep it as an improvement after the first theorem.

### 3.3 Choosing the switch time τ_c ("prediction early, direction later")

Stage 1 is better as long as its drift is below what stage 2 would give. With a good estimate at the start of the
gap ($\tilde r_0,\tilde v_0\approx0$), the drift equals $B_r$ when **[Derived]**

$$
\tfrac12\zeta\tau_c^2=B_r\quad\Rightarrow\quad\tau_c=\sqrt{2B_r/\zeta}.
\tag{N2.6}
$$

**[Example]** ω = 2: 15°, ζ = 1 → τ_c = 1.85 s; 15°, ζ = 0.5 → 2.52 s; 5°, ζ = 1 → 1.28 s. This matches what
the quick study showed (prediction as good or better for gaps up to 1–2 s).

So the worst error in a hidden interval of length $T^u$ is about

$$
\begin{cases}\tfrac12\zeta (T^u)^2 & T^u\le\tau_c\ \ (\text{prediction only, never reaches }B_r)\\
\text{at most } c_L\,B_r+B_r & T^u>\tau_c\ \ (\text{transient from }\tau_c\text{, then the ball } B_r)\end{cases}
$$

where $c_L\ge1$ is the overshoot constant of the stage-2 error system (computed in note 3: 1.66 for ω = 1,
3.03 for ω = 2 in the norm used there). This is the precise form of "min(prediction drift, direction bound)": the
bound follows the drift and then **stops growing**.

**Worked example 2 [Example]** (one sideways axis; a deliberately bad case). The leader pushes sideways at
1 m/s² for the **whole** gap (the worst a ζ = 1 leader can do), and every UWB reading is off by +1.15 m (15° at
4 m) in the same direction (the worst the noise can do). ω = 2/s, so $B_r$ = 1.71 m and τ_c = 1.85 s. The
estimate is exact at the start of the gap. Error of the estimate:

| τ (s) | Prediction only | Two-stage (reading error +1.15 m) | Two-stage (reading error −1.15 m) |
|---|---|---|---|
| 0.5 | 0.12 m | 0.12 m | 0.12 m |
| 1.0 | 0.50 m | 0.50 m | 0.50 m |
| 1.5 | 1.12 m | 1.12 m | 1.12 m |
| 1.85 (switch) | 1.71 m | 1.71 m | 1.71 m |
| 2.5 | 3.12 m | 0.96 m | 1.53 m |
| 3 | 4.50 m | 1.14 m | 1.46 m |
| 4 | 8.00 m | 0.99 m | 1.41 m |
| 6 | 18.0 m | 0.90 m | 1.40 m |
| 10 | 50.0 m | 0.90 m | 1.40 m |

How to read it:
- Up to τ_c both columns are identical: stage 1 **is** prediction.
- After τ_c, prediction keeps growing (½·1·τ²), while the two-stage estimate is pulled back and **settles**.
- It settles at reading error ± leader-push lag: 1.15 − 0.25 = 0.90 m or 1.15 + 0.25 = 1.40 m, where
  0.25 m = ζ/ω² is how far a 2/s observer lags behind a leader pushing at 1 m/s².
- It stays there however long the gap lasts: 10 s, 100 s, …

Real noise is not stuck at +1.15 m; it changes sign, so it partly averages out, and real errors are smaller (the
quick study's random-noise maxima were 1.19 m for 15°).

[Eng] Alternative: a Kalman filter that fuses z from the start does this switch "softly" (its gain grows as its
covariance grows); the quick study used that. For the theorem the two-stage version is much easier to prove, and
the code should implement what the theorem covers. Proposal: implement the two-stage version; keep the Kalman
filter as an ablation.

### 3.4 Typical-noise switch time (D55) [Ours]

The τ_c sweep (D54) showed that (N2.6) switches too late: τ_c = 0.5–1 s beat 2.82 s in every scenario. Two
reasons, both visible in (N2.6):

1. **The acceleration term should not be in the comparison.** From the same starting error, stage 2's response to
   the leader's acceleration is never larger than prediction's. Per axis, the acceleration-to-error kernels are
   $t\,e^{-\omega t}$ (stage 2, $1/(s+\omega)^2$) and $t$ (prediction, $1/s^2$). Since $0\le t\,e^{-\omega t}\le t$,
   for any $|a_i|\le\zeta$
   $$\Big|\int_0^\tau (\tau-s)e^{-\omega(\tau-s)}a_i(s)\,ds\Big|\le\zeta\int_0^\tau (\tau-s)\,ds=\tfrac12\zeta\tau^2 .$$
   So switching never costs anything on the acceleration side. **The only cost of switching is the measurement
   noise** that stage 2 lets in. [Derived; checked numerically in the tests]
2. **The noise term is a worst case.** $1.27\,\bar w$ assumes a reading error that stays at its largest value with
   the worst sign forever. After calibration (§4) the bias is removed and what is left is zero-mean noise, which
   stage 2 averages.

**Noise floor.** UWB noise, per axis, white with standard deviation $\sigma_w$, sampled every $T_s$ and held,
behaves at frequencies well below $1/T_s$ like white noise of spectral density $\sigma_w^2T_s$. The stationary
variance of the stage-2 position error is that density times $\int_0^\infty h(t)^2dt$, where
$h(t)=(2\omega-\omega^2t)e^{-\omega t}$ is the impulse response of $(2\omega s+\omega^2)/(s+\omega)^2$:
$\int_0^\infty h^2\,dt=2\omega-\omega+\omega/4=1.25\,\omega$. So **[Derived, checked numerically]**

$$
N=\sigma_w\sqrt{1.25\,\omega T_s}\qquad(\omega T_s\ll1).
\tag{N2.7}
$$

**Rule.** Switch when the worst-case prediction drift reaches the typical (1σ) noise floor:

$$
\tfrac12\zeta\tau_c^2=N\quad\Rightarrow\quad\tau_c=\sqrt{2N/\zeta}.
\tag{N2.8}
$$

**Values used.** The UWB direction noise is perpendicular to the line of sight, with per-axis std
$\sigma_\theta/\sqrt2$ (`UWBSensor`). At range $\|\Delta\|=\sqrt{18}=4.24$ m with $\sigma_\theta=5°$, that gives
$\sigma_w=\max(\|\Delta\|\sigma_\theta/\sqrt2,\ \bar\nu)=0.262$ m. With $T_s=0.05$ s (20 Hz) and ω = 1/s,
$N=0.0655$ m (the Monte Carlo value is 0.065 m). With ζ = 0.2 m/s², **τ_c = 0.81 s**, against 2.82 s from (N2.6).

**Scope.** The theorem (§5) holds for any τ_c, and its bounds still use $B_r$ from (N2.5). (N2.8) only chooses
*when* to switch. Not included: a residual bias left after calibration and NLOS errors (D52). Both would raise
$N$ and so delay the switch. (N2.6) stays as the conservative alternative.

## 4. Bias calibration while the leader is visible [Ours]

While the leader is visible, the camera gives the true direction (up to its own small error):
$\ell_c=s/\|s\|$ with the paper's feature $s\approx r/x^*$. In the body frame, $\ell_b=R_j^T\ell_c$, and the UWB
gives $b_b=R_j^Tb=\exp(\mathrm{sk}(\phi_b+\phi_n))\ell_b$.

**Linear model [Derived].** For small angles $\exp(\mathrm{sk}(\phi))\ell\approx\ell+\phi\times\ell$, so the
discrepancy is

$$
y=b_b-\ell_b\approx(\phi_b+\phi_n)\times\ell_b .
\tag{N2.7}
$$

Only the part of $\phi_b$ **perpendicular** to $\ell_b$ appears (a rotation about the line of sight does not move
it). That is also the only part that matters while the leader stays near this direction.

**Estimate [Derived].** Using $\ell\times(\phi\times\ell)=\phi-\ell(\ell^T\phi)=\phi_\perp$:

$$
\hat\phi_{b\perp}=\ell_b\times\bar y,\qquad \bar y=\text{(weighted) average of }y\text{ over the visible period}.
\tag{N2.8}
$$

In words: **average the difference between the UWB direction and the camera direction, then take its cross
product with the camera direction.** For a line of sight that changes during the visible period, the same idea
becomes a small least-squares problem with regressor $-\mathrm{sk}(\ell_b)$, solved recursively with a
forgetting factor so that a slowly varying bias is tracked [Eng].

**What it achieves.**

| Error source | Without calibration | With calibration |
|---|---|---|
| Constant bias $\phi_b$ | full $\|\phi_b\|$ every reading | removed (up to the items below) |
| Noise $\phi_n$ (worst case, deterministic) | $\bar\phi_n$ | $\bar\phi_n$ in the hidden reading, plus up to $\bar\phi_n$ left in the estimate → $2\bar\phi_n$ |
| Noise (random, independent samples) | σ | σ in the reading, plus σ/√N left in the estimate |
| Camera direction error | — | ≈0.7° (5 cm at 4 m) added to the estimate |

So, in the worst case, calibration turns $\theta\le\|\phi_b\|+\bar\phi_n$ into
$\theta\le2\bar\phi_n+\theta_{cam}$. It **pays off when the bias is larger than the noise** (e.g. bias 10°,
noise 5°: 15° → 10.7° worst case; with random noise: about 15° → 5.3°). **[Example]** 3 s visible at 20 Hz gives
N = 60, so random noise of 15° leaves about 15°/√60 ≈ 1.9° in the estimate, if the samples were independent.
UWB errors from multipath are probably correlated over time, so the real N is smaller (open item).

**Worked example 3 [Example]** (random noise, seed 0). The leader is visible for 3 s; UWB at 20 Hz gives 60
readings, with the line of sight toward $[4,1,1]$ and a true bias of 10° about the body z axis.
- Only 9.72° of the bias moves the reading. The rest is a rotation about the line of sight itself, which (N2.7)
  says is invisible and harmless.
- Each reading: $y=b_b-\ell_b$ (UWB direction minus camera direction).
- Average the 60 $y$'s, take $\hat\phi_{b\perp}=\ell_b\times\bar y$ (N2.8):

| Direction noise (random, per reading) | Bias estimate | Bias left after correction | Rule of thumb σ/√60 |
|---|---|---|---|
| 5° | 10.39° | **0.70°** | 0.65° |
| 15° | 7.78° | **2.53°** | 1.94° |

So a 10° bias drops to under 1° (5° noise) or about 2.5° (15° noise) after one 3 s visible period. At 4 m, the
remaining bias then costs 0.05 m or 0.18 m instead of 0.7 m. (The 15° case is a bit worse than σ/√N because the
small-angle formula (N2.7) loses accuracy at 15°.)

**Why a direction-dependent bias is not fatal.** Real AoA errors depend on the direction (C7: worse at some
elevations; C12: best within ±45°). In formation the leader sits near the **same body direction** during visible
and hidden periods (the desired feature $s^*$ fixes it), so the bias calibrated while visible is the bias near the
operating direction. If the leader moves far from it during a gap, the residual grows; model it as
$\|\phi_b(\ell_1)-\phi_b(\ell_2)\|\le k_\phi\,\angle(\ell_1,\ell_2)$ (assumption to source).

## 5. Switching: the whole estimator and the theorem shape

### 5.1 Modes and handovers [Ours]

| Event | What happens |
|---|---|
| Visible | Base observer (6) of the paper on $(e,\hat v)$ [Paper]; bias calibration (N2.8) runs |
| Visible → hidden (τ = 0) | $\hat r\leftarrow x^*s$ (last camera value), $\hat v$ kept from the observer, adaptive gain $\hat\zeta$ **frozen** (note 1 §7) |
| Hidden, τ < τ_c | Stage 1, (N2.2) |
| Hidden, τ ≥ τ_c | Stage 2, (N2.4) with $z$ from (N2.1) |
| Hidden → visible | $\hat e\leftarrow e$ measured; $\hat v$ kept; $\hat\zeta$ unfrozen |

### 5.2 Theorem shape for the estimation error [Derived, sketch; to be made rigorous]

Let $X_k=\|(\tilde r,\tilde v)\|$ at the start of the k-th hidden interval.

1. **Hidden interval (any length).** From (N2.3) and (N2.5), the error during the interval is at most
   $H(X_k)=c_L\big((1+\tau_c)X_k+q_1\big)+B$, with $q_1=\zeta\tau_c(1+\tau_c/2)$ and $B$ from (N2.5). This is
   **linear in $X_k$ and does not depend on the length $T^u$**.
2. **Re-acquisition.** $\hat e$ is reset to the measurement, so $\tilde r$ drops to the camera error; $\tilde v$ is
   unchanged. The error does not increase.
3. **Visible interval of length $T^s$.** Note 3 §2.1 (sharper than note 1 §6): the base observer gives
   $\|x(t)\|\le e^{-\lambda t}\|x_0\|+\zeta/\lambda$ with $\lambda=\lambda_{\min}(M)$, for any $\hat\zeta\ge0$.
4. **Recursion.** $X_{k+1}\le e^{-\lambda T^s}H(X_k)+\zeta/\lambda$. This contracts when

$$
e^{-\lambda T^s}\,c_L\,p_1<1
\quad\Longleftrightarrow\quad
T^s>T^s_{\min}=\frac{1}{\lambda}\ln\!\big(c_L\,p_1\big),
\tag{N2.9}
$$

with $p_1=\|\Phi_1(\tau_c)\|$ the growth of stage 1 (note 3 §2.2; roughly $1+\tau_c/x^*$ in the norm used there).

**Candidate Theorem (estimation) [Ours, hypothesis H5].** Under Assumption 1 and Lemma 1, if every visible interval
is longer than $T^s_{\min}$, the estimation error is uniformly ultimately bounded, **for hidden intervals of any
length**, with an ultimate bound that depends on ζ, ω, $\bar w$ (so on the residual direction error θ, the range
noise and the distance) and $\beta_\epsilon$.

Compare with the prediction-only papers (B9, B11–B13): they need **both** a minimum visible time and a
**maximum hidden time**. Ours needs only the first. That is the core of the contribution.

**[Example]** Computed in note 3 §2: $T^s_{\min}$ ≈ 0.6–1.1 s for follower 2 and 0.15–0.3 s for follower 3.

## 6. From estimation error to formation error (open: check C13)

The controller of the paper uses $\delta_j=[e^T,\hat v^T]^T$; during gaps we feed it the estimate. A bounded
estimation error acts as a bounded disturbance on the formation loop. To conclude that the **formation** error stays
bounded we need the closed loop to be **input-to-state stable (ISS)** with respect to that disturbance. Two
difficulties:

- The paper's controller has a hard input limit ($\|\mu\|\le\beta$, tanh). A saturated double integrator is
  **not** globally ISS: if the disturbance plus the leader's acceleration exceed what the input limit can cancel,
  the error can grow. So the result will be **regional**: valid while ζ + (effect of the estimation error) stays
  below the input margin $\beta/m$ ($\mu$ is the deviation from the hover thrust, D14; 5/1.3 = 3.85 m/s² with
  the paper's numbers).
- The controller is a learned (critic/actor) approximation; its proof in the paper (Theorem 2/3) assumes the true
  state. We need a robustness version: e.g. a Lyapunov function of the learned closed loop whose derivative gets
  an extra term proportional to the estimation error.

**Check C13 (new; C8 is a paper ID):** does the base paper's closed loop admit an ISS-type bound with respect to state-estimate
error, under its input limit? First step: read the paper's controller proof again for where the true state is
used.

## 7. Design proposals (to confirm before coding)

| Item | Proposal | Label |
|---|---|---|
| Measurement while hidden | z = d·b_c (N2.1), one 3-D position measurement | [Ours] |
| Hidden estimator | Two stages: prediction (N2.2) until τ_c, then observer (N2.4) | [Ours] |
| Switch time | τ_c from (N2.6), computed from ζ (or its adaptive estimate), ω and the direction accuracy | [Ours] |
| Observer speed | ω chosen for the position/velocity trade-off; start with ω = 1–2 /s, tune in simulation | [Eng] |
| Bias calibration | (N2.8) with recursive least squares and a forgetting factor while visible | [Ours] |
| Handovers | As in §5.1 | [Ours] |
| Kalman filter (quick-study style) | Ablation only | [Eng] |
| First theorem | Estimation error, constant gains, line of sight treated per axis; formation part after check C13 | [Ours] |

## 8. Open items

- Rotation composition in Lemma 1 (second-order term); 3-D norm factor in (N2.5).
- Compute $k_v$ (visible mode) and $c_L$ (stage 2 overshoot) for the paper's gains, to get a real $T^s_{\min}$.
- Realistic direction noise, bias and their time correlation; check C12 and C7 numbers for a source.
- Check C13 (ISS of the base controller under its input limit).
- Whether the leader-motion model in stage 1 should be better than constant velocity (e.g. the last estimated
  acceleration) — easy to add, changes $q_1$.
