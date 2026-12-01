# Phase 3 maths note 5: the estimation theorem made rigorous (note 2 §5.2, note 3 §2, note 4 §6)

Written 2026-11-30 (D65). Purpose: turn the theorem sketch of note 2 §5.2 into statements with complete proofs,
for the note 2 estimator (Theorem 1) and for option C1 (Theorem 2), and say exactly what is still open.
Labels: **[Paper]**, **[Ours]**, **[Derived]** (our algebra), **[Eng]**, **[Example]** (assumed values).
Constants: `scripts/proof_constants.py` -> `results/phase3/proof/constants.txt`; every bound is checked against
direct simulation of the error equations in `tests/test_proof_constants.py`.

## 0. Summary

1. **One physical norm** throughout: $y=(\tilde r,\tilde v)$ in (m, m/s), $\tilde r=x^*\tilde e$. The base observer's
   Lyapunov argument still holds in this norm, so the "mixed units" looseness of note 3 §2.2 is gone.
2. **No $\sqrt3$ factor.** Every error system is (per-axis matrix) $\otimes I_3$ with inputs bounded in the 3-D norm,
   so the per-axis worst-case gains (computed with vector kernels) bound the 3-D norms directly (closes note 2 §8).
3. **Lemma 1 exactly.** The residual direction error after bias correction is at most
   $\|\phi_b+\phi_n-\hat\phi_b\|$, with no second-order term (closes note 2 §8; one citation still to verify).
   The UWB sample-and-hold lag is included.
4. **Theorem 1 (note 2 estimator).** If every visible interval lasts at least $T>T_{\min}=\ln h_1/\lambda$, the
   estimation error is uniformly ultimately bounded, **for hidden intervals of any length**, including a last one
   that never ends. Follower 2: $T_{\min}=0.26$-$0.39$ s (note 3, mixed norm: 0.6-1.1 s); follower 3: 0.06-0.09 s.
5. **Theorem 2 (C1).** Same statement with a two-variable comparison recursion (observer error, acceleration
   filter). Under the zeta-only assumption, $T_{\min}\approx1.7$-$2.2$ s with the current [Eng] settings: C1 needs
   **longer** visible intervals than note 2's estimator to be covered by the theorem (sufficient condition).
6. **What stays loose:** the ultimate bounds (3-15 m for the example noise bound) are worst-case sums. They prove
   boundedness and the structure; they are not size predictions. The closed-loop (formation) corollary through
   C13 is therefore **not yet closable**: the estimate balls C13 certifies are much smaller (§7).

## 1. Assumptions

| # | Assumption | Label |
|---|---|---|
| A1 | Leader acceleration bounded: $\|a_i(t)\|\le\zeta$ (3-D norm) | [Paper] Assumption 1 |
| A2 | While visible, the camera gives $e$ and $\dot e$ (D15 "exact"); the observer (6) uses the actual thrust (D20) | [Paper]/[Eng] |
| A3 | UWB (eqs. (8)-(9)): range noise $\lvert\nu\rvert\le\bar\nu$, direction noise $\|\phi_n\|\le\theta_n$, samples every $T_s$, held | [Ours] |
| A4 | Bias calibration residual $\|\phi_b-\hat\phi_b\|\le\theta_b$ after the first visible interval | [Ours], shown in §2.1 (Prop. 4) |
| A5 | Relative position and speed bounded: $\|r\|\le\bar r$, $\|v\|\le\bar V$ | [Ours], closed-loop consistency (§7) |
| A6 | Every visible interval lasts at least $T$; hidden intervals have any length (possibly infinite) | [Ours] |
| A7 | $\tau_c\ge T_s$ (a UWB sample exists when stage 2 starts) | [Eng] |

A3 is a worst-case (bounded) noise model; the simulator's Gaussian noise satisfies it only with high probability.

## 2. Lemma 1' (measurement error) and the Kronecker structure

**Lemma 1'.** With $z$ the held, bias-corrected UWB position (N2.1),
$\|w(t)\|=\|z(t)-r(t)\|\le\bar w:=\bar r(\theta_b+\theta_n)+\bar\nu+\bar V T_s$.

*Proof.* At a sample time $t_k$: $b_c=R\,E\,R^T\ell$ with $E=\exp(-\mathrm{sk}\,\hat\phi_b)\exp(\mathrm{sk}(\phi_b+\phi_n))$.
Conjugation by $R$ keeps the rotation angle, so the angle between $b_c$ and $\ell$ is at most the angle $\theta$ of
$E$. **Claim:** for $\|a\|,\|b\|<\pi$, the angle of $\exp(-\mathrm{sk}\,b)\exp(\mathrm{sk}\,a)$ is at most
$\|a-b\|$. *Proof of the claim.* Give SO(3) the bi-invariant metric with $\|\mathrm{sk}\,x\|=\|x\|$; its
geodesics through $I$ are $\exp(s\,\mathrm{sk}\,x)$, so the distance is $d(R_1,R_2)=$ angle of $R_1^TR_2$ (angle
$\le\pi$), and $\exp(-\mathrm{sk}\,b)=\exp(\mathrm{sk}\,b)^T$. (i) A bi-invariant metric has sectional curvature
$K(X,Y)=\tfrac14\|[X,Y]\|^2\ge0$ for orthonormal $X,Y$ (Milnor 1976 [M76]); on SO(3) with this metric
$K\equiv\tfrac14$, so the conjugate radius is $2\pi$. (ii) Rauch comparison with flat space (Cheeger and Ebin,
Ch. 1 [CE75]): for $K\ge0$ and $\|v\|$ below the conjugate radius, $\|d\exp_I(v)[u]\|\le\|u\|$. (iii) The curve
$c(s)=\exp(\mathrm{sk}(b+s(a-b)))$, $s\in[0,1]$, stays where $\|b+s(a-b)\|\le\max(\|a\|,\|b\|)<\pi<2\pi$, so by
(ii) its length is at most $\|a-b\|$, hence $d(\exp\mathrm{sk}\,b,\exp\mathrm{sk}\,a)\le\|a-b\|$. ∎ [Derived from
the two cited theorems; the combined statement was not found stated in one source.] Checked numerically on
$7\times10^5$ random pairs, ratio $\le1$, equality for parallel vectors (`test_lemma1_rotation_angle_bound`).

[M76] J. Milnor, "Curvatures of left invariant metrics on Lie groups," *Adv. Math.*, 21(3):293-329, 1976,
DOI 10.1016/S0001-8708(76)80002-3 (verified 2026-11-30). [CE75] J. Cheeger and D. G. Ebin, *Comparison Theorems in
Riemannian Geometry*, North-Holland, 1975 (AMS Chelsea reprint, 2008), **Corollary 1.35** ("Corollary of
Rauch I"): for $K_{M_2}\ge K_{M_1}$, $\exp_{p_1}$ an embedding on $B_r(0)$, $\exp_{p_2}$ nonsingular there and a
linear isometry $I$, every curve $\gamma$ in $\exp_{p_1}(B_r(0))$ satisfies
$L[\gamma]\ge L[\exp_{p_2}\circ I\circ\exp_{p_1}^{-1}(\gamma)]$. Used with $M_1=\mathbb R^3$ (flat, $\exp$ = identity),
$M_2=$ SO(3) ($K\equiv\frac14$, $\exp_I$ nonsingular for $\|v\|<2\pi$), $\gamma$ the segment from $b$ to $a$, $r=\pi$.
Same statement: [dC92] M. P. do Carmo, *Riemannian Geometry*, Birkhäuser, 1992, Ch. 10, Prop. 2.5. (Numbers as
cited by Huang, Jiradilok, Mossel, arXiv:2511.05434, Thm. A.2, and Fetecau, Park, arXiv:2306.04856, Thm. 3.1; the
neighbouring numbers in Cheeger-Ebin, Thm. 1.34 = Rauch II and Cor. 1.36, are cited consistently in
arXiv:1707.09618. Read once in a library copy before submission.) So $\theta\le\|\phi_b+\phi_n-\hat\phi_b\|\le\theta_b+\theta_n$, and as
in Lemma 1, $\|z(t_k)-r(t_k)\|\le\bar r\theta+\bar\nu$. Between samples,
$\|r(t_k)-r(t)\|\le\int_{t_k}^t\|v\|\le\bar V T_s$. ∎

### 2.1 Proposition 4: what the bias calibration achieves (A4) [Derived] (2026-12-01, D70)

Calibrator (`bias_calibration.py`, note 2 §4): RLS with forgetting λ = 0.995 per sample and a truncated solve
(E27): $\hat\phi=A_P^{+}c$, $A=\sum_k\lambda^{K-k}(I-\ell_k\ell_k^T)$, $c=\sum_k\lambda^{K-k}\ell_k\times y_k$,
$P$ = projector on the kept eigenvectors of $A$. Model: $b_k=\exp(\mathrm{sk}(\phi_b+\phi_{n,k}))\ell_k$, so
$y_k=b_k-\ell_k=(\phi_b+\phi_{n,k})\times\ell_k+\varepsilon_k$ with
$\|\varepsilon_k\|\le e_2:=e^{\theta}-1-\theta$, $\theta=\|\phi_b\|+\theta_n$ (Taylor remainder of $\exp$).
Since $\ell\times(x\times\ell)=(I-\ell\ell^T)x$ (unit $\ell$), $c=A\phi_b+\sum_k\lambda^{K-k}[(I-\ell_k\ell_k^T)
\phi_{n,k}+\ell_k\times\varepsilon_k]$, hence exactly

$$
\hat\phi-P\phi_b=A_P^{+}\sum_k\lambda^{K-k}\big[(I-\ell_k\ell_k^T)\phi_{n,k}+\ell_k\times\varepsilon_k\big].
\tag{N5.7}
$$

**Proposition 4.** (i) Worst case, $\|\phi_{n,k}\|\le\theta_n$: $\|\hat\phi-P\phi_b\|\le\kappa(\theta_n+e_2)$,
$\kappa=\sum_k\lambda^{K-k}/w_{\min}(\text{kept})\ge1$; $\kappa=1$ for a constant line of sight. Bounded noise
can imitate a bias, so the residual can be as large as the noise: the worst-case $\theta_b+\theta_n$ of Lemma 1'
is about $2\theta_n$ (hence 2σ + residual = 11° in §6, D69). (ii) Typical, iid zero-mean noise perpendicular to
$\ell$ with total RMS σ, constant $\ell$: RMS $\|\hat\phi-P\phi_b\|\approx\sigma\sqrt{\sum_j\lambda^{2j}}/\sum_j\lambda^j$
(+ at most $\kappa e_2$ from the linearisation): **0.65°** after one 3 s visible interval (60 samples),
**0.25°** in steady state (σ = 5°). (iii) The unobservable part $(I-P)\phi_b$ (along the calibration line of
sight) moves the reading only when the line of sight turns, by at most $\|(I-P)\phi_b\|\,\delta$ to first order
for a turn δ [first order only].

So A4 holds with $\theta_b=\kappa(\theta_n+e_2)+\|\phi_b\|\delta$ (worst case) after the first visible sample, and
with ~1° typically. Checked on the real class (`tests/test_calibration_bound.py`: bound respected with
adversarial noise and a varying line of sight; typical RMS 0.64° vs 0.65° predicted).

**Kronecker structure [Derived].** In every mode the error equations have the form
$\dot y=(A\otimes I_3)y+(g_a\otimes I_3)a_i+(g_w\otimes I_3)w$ with a per-axis matrix $A$ and vectors $g$. Then
$\|e^{(A\otimes I)t}\|=\|e^{At}\|$ and $\|(e^{As}g\otimes I)u\|=\|e^{As}g\|\,\|u\|$, so

$$
\Big\|\int_0^t(e^{As}g\otimes I_3)u(t-s)\,ds\Big\|\le\int_0^\infty\|e^{As}g\|\,ds\;\sup\|u\|=:\gamma_g\sup\|u\| .
\tag{N5.3}
$$

The 3-D bounds use the same constants as one axis; the $\sqrt3$ of note 2 §3.2 is not needed.

## 3. The note 2 estimator, mode by mode

### 3.1 Visible [Derived from paper eq. (7)]

With $W=\tfrac12\|y\|^2$, $y=(x^*\tilde e,\tilde v)$, along eq. (7):
$\dot W=-\alpha\|\tilde r\|^2-\tfrac{\kappa}{x^*}\|\tilde v\|^2+(1+\tfrac1{x^{*2}})\tilde r^T\tilde v+\tilde v^Ta_i
-\hat\zeta\,\tilde v^T\mathrm{sat}(\tilde v/x^*,\epsilon)$. The last term is $\le0$ for any $\hat\zeta\ge0$
(componentwise sign), so with $M=\begin{bmatrix}\alpha&-c\\-c&\kappa/x^*\end{bmatrix}$, $c=\tfrac12(1+1/x^{*2})$,
$\lambda=\lambda_{\min}(M)$:

$$
\|y(t)\|\le e^{-\lambda t}\|y(0)\|+\zeta/\lambda .
\tag{N5.1}
$$

$\lambda=1.176$ 1/s (follower 2), 4.968 1/s (follower 3) (note 3's (N3.1), mixed norm: 1.233, 4.993).

### 3.2 Hidden interval of any length [Derived]

Stage 1 ($\tau<\tau_c$): $A_1=\begin{bmatrix}0&1\\0&0\end{bmatrix}$, $g_a=(0,1)$, no $w$:
$\|y(\tau)\|\le p_1\|y_0\|+q_1$, $p_1=\|\Phi_1(\tau_c)\|$, $q_1=\zeta\int_0^{\tau_c}\|\Phi_1(s)g_a\|ds$.
Stage 2 ($\tau\ge\tau_c$): $A_2=\begin{bmatrix}-2\omega&1\\-\omega^2&0\end{bmatrix}$, $g_a=(0,1)$,
$g_w=(-2\omega,-\omega^2)$: $\|y(\tau)\|\le c_L\|y(\tau_c)\|+\gamma_a\zeta+\gamma_w\bar w$,
$c_L=\sup_t\|e^{A_2t}\|\ge1$. Together, for every $\tau\ge0$ of a hidden interval of **any** length:

$$
\sup_\tau\|y(\tau)\|\le h_1\|y_0\|+h_0,\qquad h_1=c_Lp_1,\quad h_0=c_Lq_1+\gamma_a\zeta+\gamma_w\bar w .
\tag{N5.2}
$$

(For $\tau<\tau_c$ the stage-1 bound is smaller since $c_L\ge1$.)

### 3.3 Handovers

Visible -> hidden: $\hat e\leftarrow$ camera value, so $\tilde r=0$; hidden -> visible: the same. Both resets only
remove a component of $y$, so $\|y\|$ never increases at a handover.

## 4. Theorem 1 (note 2 estimator) [Ours]

**Theorem 1.** Under A1-A7, let $X_k=\|y\|$ at the start of the $k$-th hidden interval. If
$\rho=e^{-\lambda T}h_1<1$, i.e.

$$
T>T_{\min}=\frac{\ln h_1}{\lambda},
\tag{N5.4}
$$

then $X_k\to X^*=\big(e^{-\lambda T}h_0+\zeta/\lambda\big)/(1-\rho)$ geometrically, and for all large $t$

$$
\|y(t)\|\le h_1X^*+h_0+\zeta/\lambda ,
\tag{N5.5}
$$

whatever the lengths of the hidden intervals (a last hidden interval that never ends included).

*Proof.* By (N5.2) and §3.3, the error at the end of hidden interval $k$ is at most $h_1X_k+h_0$. By (N5.1) over
the following visible interval of length $T_k\ge T$, $X_{k+1}\le e^{-\lambda T}(h_1X_k+h_0)+\zeta/\lambda$, a
contraction with factor $\rho$. During a hidden interval the error is at most $h_1X_k+h_0$; during a visible one it
is at most the error at its start plus $\zeta/\lambda$. A never-ending hidden interval keeps the bound
$h_1X_k+h_0$. ∎

**Comparison with the prediction-only literature (B9, B11-B13):** they need a minimum visible time **and** a maximum
hidden time; Theorem 1 needs only the first. ($h_0$ contains no hidden length because stage 2 is a stable system
driven by bounded inputs; prediction alone grows like $\zeta\tau^2/2$.)

## 5. Theorem 2 (C1) [Ours]

C1 error states (note 4, zeta only, no jerk bound): hidden $z=(\tilde r,\tilde v,\hat a)$ with
stage 1 $\dot{\tilde r}=\tilde v,\ \dot{\tilde v}=a_i-\hat a,\ \dot{\hat a}=-\lambda_f\hat a$ and stage 2
$\dot{\tilde r}=-L_1(\tilde r+w)+\tilde v,\ \dot{\tilde v}=a_i-\hat a-L_2(\tilde r+w),\ \dot{\hat a}=L_3(\tilde r+w)$
(characteristic polynomial $(s+\omega)^2(s+\omega_a)$); (N5.2) holds for $z$ with its own $h_1,h_0$. Visible: the
observer part obeys (N5.1); the filter (N4.1) state $q=(\tilde v_b,\hat a)$ obeys
$\|q(t)\|\le c_fe^{-\sigma t}\|q(0)\|+g_f\zeta$ ($\sigma=\omega_v/2$ [Eng], $c_f=\sup_t\|e^{A_ft}\|e^{\sigma t}$).
At re-acquisition $\tilde v_b\leftarrow0$, $\hat a$ kept.

**Theorem 2.** With $X_k$, $Y_k$ the norms of the observer error and of $q$ at the start of hidden interval $k$,
$S_k=X_k+Y_k$ obeys $S_{k+1}\le(e^{-\lambda T}+c_fe^{-\sigma T})(h_1S_k+h_0)+\zeta/\lambda+g_f\zeta$. If

$$
\rho=h_1\big(e^{-\lambda T}+c_fe^{-\sigma T}\big)<1,
\tag{N5.6}
$$

the error the controller uses, $(\tilde r,\tilde v)$, is ultimately bounded by $h_1S^*+h_0+\zeta/\lambda$, for hidden
intervals of any length. (*Proof* as Theorem 1, with $\|z_0\|\le X_k+Y_k$; the rank-one recursion matrix has
spectral radius $\rho$. While visible $\hat a$ may overshoot by $c_f$, but the controller does not use it.)

### 5.1 Theorem 2' (C1 under a jerk bound) [Ours] (2026-11-30, D68)

**Assumption 1'.** $\|a_i\|\le\zeta$ and $\|\dot a_i\|\le J$. Error state $z'=(\tilde r,\tilde v,\tilde a)$ with
$\tilde a=a_i-\hat a$:
- stage 1: $\dot{\tilde r}=\tilde v,\ \dot{\tilde v}=\tilde a,\ \dot{\tilde a}=-\lambda_f\tilde a+(\dot a_i+\lambda_fa_i)$,
  input bound $J+\lambda_f\zeta$;
- stage 2: $\dot{\tilde r}=-L_1(\tilde r+w)+\tilde v,\ \dot{\tilde v}=\tilde a-L_2(\tilde r+w),\
  \dot{\tilde a}=\dot a_i-L_3(\tilde r+w)$: driven by $J$ and $w$ only, **no ζ**;
- visible filter (N4.1), $e_b=v-\bar v$: $\dot e_b=\tilde a-k_1e_b,\ \dot{\tilde a}=\dot a_i-k_2e_b$; with
  $e_b=0$ at re-acquisition and the double pole,
  $|\tilde a(T)|\le(1+\omega_vT)e^{-\omega_vT}|\tilde a_0|+\tfrac{2}{\omega_v}J$ (exact).

Per-component kernels as in §7.1; recursion on $(|\tilde v|,|\tilde a|)$ at the gap starts with matrix
$P=\mathrm{diag}(e^{-\lambda T},(1+\omega_vT)e^{-\omega_vT})\,M_h$.

**Theorem 2'.** Under A1', if $\rho(P)<1$ the errors are ultimately bounded per component, for hidden intervals of
any length. Numbers (D63 values, J = 0.94 ζ, T = 3 s, `scripts/proof_formation.py`):

| | Theorem 2 (ζ only) | Theorem 2' (ζ and J) |
|---|---|---|
| $T_{\min}$ f2 / f3 | 1.7-2.2 s | **0.57-0.66 s / 0.29-0.33 s** |
| ultimate $(B_r,B_v)$, ζ 0.2, f2, 5° | 1.49 m, 2.05 m/s | 1.41 m, 2.26 m/s |
| same, noise-free | 0.73, 0.99 | 0.68, 1.25 |

So the jerk bound fixes C1's long minimum visible time but **not** its worst-case size: the worst case under
A1' is an acceleration rotating at $J/\zeta=0.94$ rad/s, faster than $\omega_a=0.75$, where C1 and note 2 are
equal (§5.2). Checked against simulation (rotating $a_i$ with $\|a_i\|=\zeta$, $\|\dot a_i\|=J$): ≤ 54 % of the
bound (`tests/test_proof_formation.py`).

### 5.2 Proposition 3 (slowly varying leader acceleration) [Derived]

For $a_i=\zeta\sin(\nu t)$ per axis, the stage-2 steady-state error amplitudes are $|H(j\nu)|\zeta$ with
note 2: $H_r=1/(s+\omega)^2$, $H_v=(s+2\omega)/(s+\omega)^2$; C1: $H_r=s/d_3$, $H_v=s(s+L_1)/d_3$,
$d_3=(s+\omega)^2(s+\omega_a)$. By superposition a sum of sinusoids gives at most the sum of amplitudes.

| ν (rad/s) | note 2 $|H_v|$ | C1 ω_a 0.5 | C1 ω_a 0.75 | C1 ω_a 1.5 |
|---|---|---|---|---|
| 0.05 | 1.33 | 0.16 | 0.11 | 0.07 |
| 0.19 | 1.32 | 0.55 | 0.40 | 0.25 |
| 0.50 | 1.22 | 1.00 | 0.84 | 0.57 |
| 0.94 | 1.00 | 1.02 | 0.96 | 0.78 |

C1's velocity error is the smaller one for $\nu<\nu^*$ = 0.87 / 1.06 / 1.50 rad/s (ω_a 0.5 / 0.75 / 1.5); its
low-frequency gain vanishes ($H_v(0)=0$; note 2: $2/\omega$). Scenario A's leaders have ν = 0.19-0.94 rad/s
(0.03-0.15 Hz), so C1's steady-state velocity error is 1.04-3.3x smaller there; consistent in direction with D66 (V4), which
measured the formation error (a different quantity, also shaped by the controller's low-pass). This is the paper's statement of C1's benefit:
**Theorem 2/2' guarantee boundedness for any leader; Proposition 3 quantifies the gain for slowly varying
manoeuvres.** Larger ω_a widens the band but raises the noise (note 4 §4): part of the tuning. Checked by
simulation (`test_proposition3_sinusoid_steady_state`, 1 %).

## 6. Numbers [Example noise bound: $\bar r=5.24$ m, $\theta_b+\theta_n=11°$, $\bar\nu=0.2$ m, $\bar V=1$ m/s, $T_s=0.05$ s, so $\bar w=1.26$ m]

ω = 1.5; C1 with ω_a 0.75, fade 0.2, ω_v 2 (the [Eng] starting values of D63).

| Follower | ζ | Estimator | τ_c (s) | $h_1$ | $h_0$ (m) | $T_{\min}$ (s) | ultimate bound at $T=2T_{\min}$ |
|---|---|---|---|---|---|---|---|
| 2 | 0.2 | note 2 | 0.90 | 1.58 | 2.77 | 0.39 | 8.5 |
| 2 | 0.2 | C1 | 1.41 | 3.49 | 4.45 | 2.20 | 6.7 |
| 2 | 0.5 | note 2 | 0.57 | 1.35 | 3.29 | 0.26 | 15.3 |
| 2 | 0.5 | C1 | 1.04 | 2.79 | 5.37 | 1.99 | 9.7 |
| 3 | 0.2 | note 2 | 0.90 | 1.58 | 2.77 | 0.09 | 3.3 |
| 3 | 0.2 | C1 | 1.41 | 3.49 | 4.45 | 1.90 | 6.4 |
| 3 | 0.5 | note 2 | 0.57 | 1.35 | 3.29 | 0.06 | 4.0 |
| 3 | 0.5 | C1 | 1.04 | 2.79 | 5.37 | 1.68 | 9.0 |

(The ultimate bound is in the mixed physical norm $\|(\tilde r,\tilde v)\|$; the C1 bound at $2T_{\min}$ is
smaller than note 2's only because $2T_{\min}$ is longer for C1.)

Reading:
- **Note 2 estimator:** visible intervals of 0.4 s (follower 2) or 0.1 s (follower 3) suffice. Every scenario we
  run satisfies this except some B1 visible intervals for follower 2 (D52: 0.3-0.6 s; B1T's shortest visible
  intervals are not recorded yet).
- **C1:** the theorem needs ~2 s of visibility. The cause is the acceleration estimate: its stage-1 growth
  ($p_1$ 2.0-2.4 vs 1.3-1.5) and the filter's slow settling ($\sigma=1$ 1/s). Scenario A (3 s visible) is covered;
  B1 (0.3-0.6 s visible) is not. This is a sufficient condition (the simulations run fine), but it is a real theoretical cost of C1
  and a tuning input (faster $\omega_v$, shorter $\tau_c$, stronger fade shrink it).
- **Ultimate bounds:** $h_0$ is dominated by $\gamma_w\bar w\approx2.3$-$3.6$ m and stacks every worst case. The
  simulated errors are 0.3-0.5 m. These numbers prove boundedness; they do not predict sizes.

## 7. The closed loop (formation): what can and cannot be claimed yet

Corollary shape: if the estimation error is ultimately inside the ball C13 certifies, the formation error is
ultimately bounded (regionally). Two links are missing:
1. **Size.** C13 certifies balls of about (0.7-0.8 m, 0.8-1.2 m/s) (stiff controller; `results/phase3/stiff/c13.txt`),
   while (N5.5) gives 3-15 m. With these worst-case constants the corollary does not close.
2. **Consistency.** A5 ($\bar r$, $\bar V$) is itself a consequence of the formation bound: a fixed-point
   (small-gain) condition $\bar r\ge\|\Delta\|+F(\text{estimation bound}(\bar r))$ must be checked.

Ways to close it, in order of value: (a) tighter estimation bounds (Lyapunov-weighted norm for stage 2,
per-component bounds, carrying the reset of $\tilde r$ into the recursion); (b) a typical-noise (probabilistic)
version of $\bar w$, as (N2.8) did for $\tau_c$; (c) a stiffer controller (C13 already certifies q = 160). Until
then the paper states Theorems 1-2 for the estimate and supports the formation claim with simulation and the
numerical C13 check, saying so explicitly.

### 7.1 Tightened per-component bounds and where the corollary closes (2026-11-30, D67) [Derived]

Three changes to the bound of §4, none new assumptions:
1. **Reset used.** Every hidden interval starts with $\tilde r=0$ (§3.3), so the recursion runs on $|\tilde v|$
   only (C1: on $(|\tilde v|,|\hat a|)$), not on $\|y\|$.
2. **Per component, exact kernels.** For each component $k$ of the hidden error,
   $|y_k(\tau)|\le\sup_\tau|\Phi(\tau)_{k,:}|\,|y_0|+\zeta\sup_\tau\int|\text{kernel}_{k,a}|+\bar w\sup_\tau\int|\text{kernel}_{k,w}|$
   over the switched system (stage 1 then stage 2). By the Kronecker structure (§2) the same numbers bound the
   3-D norm of each component, and each per-axis component.
3. **Visible position from eq. (7) directly.** $\dot{\tilde r}=-\alpha\tilde r+\tilde v$ is linear in
   $\tilde r$, with $\tilde r=0$ at re-acquisition, so $|\tilde r|\le\sup|\tilde v|/\alpha$; visible velocity from
   (N5.1) with $y_0=(0,\tilde v_0)$: $|\tilde v|\le|\tilde v_0|+\zeta/\lambda$.

Result: ultimate per-component bounds $(B_r,B_v)$ for visible intervals $\ge T$ (`scripts/proof_formation.py`;
T = 3 s as in A5; $\bar w=0.47$ m = 5° at $\sqrt{18}$ m + 0.1 m, the C13 ball's assumption):

| ζ | Estimator | f2 $(B_r,B_v)$ | f3 $(B_r,B_v)$ | noise-free f2 / f3 |
|---|---|---|---|---|
| 0.2 | note 2 | 0.87 m, 1.15 m/s | 0.72 m, 0.87 m/s | (0.25, 0.62) / (0.13, 0.35) |
| 0.2 | C1 | 1.49, 2.05 | 1.21, 1.72 | (0.73, 0.99) / (0.50, 0.70) |
| 0.5 | note 2 | 1.09, 2.08 | 0.88, 1.39 | (0.48, 1.55) / (0.28, 0.87) |
| 0.5 | C1 | 1.85, 3.30 | 1.41, 2.55 | (1.12, 2.26) / (0.72, 1.54) |

(§4/§6 gave 3-15 m in the mixed norm; simulated maxima are ~0.35 m and ~0.5 m/s.)

**C13 with these balls** (`results/phase3/proof/formation.txt`): certified (regional; formation per axis):

| Case | Paper controller (q 10) | Stiff (q 160) |
|---|---|---|
| ζ 0.2, note 2, $\bar w$ 0.47 | f3 only (≤ 8.1 m) | f2 ≤ 6.4 m, f3 ≤ 5.2 m |
| ζ 0.2, note 2, noise-free | f2 ≤ 4.8 m, f3 ≤ 4.0 m | f2 ≤ 3.2 m, f3 ≤ 2.0 m |
| ζ 0.2, C1 | noise-free only (≤ 7.4 / 6.8 m) | noise-free only (≤ 5.4 / 4.1 m) |
| ζ 0.5, note 2 | no | noise-free only (≤ 8.5 / 5.3 m) |
| ζ 0.5, C1 | no | no |

**Findings.**
- **The velocity bound is the binding one.** C13's capacity (largest certified $B_r$ per $B_v$): the paper
  controller certifies nothing beyond $B_v\approx1$-1.5 m/s, the stiff one nothing at 2.5 m/s, while position
  balls up to ~4 m pass at small $B_v$.
- **Corollary 1 (statable now) [Ours].** For ζ = 0.2 and $\bar w\le0.47$ m (only ζ 0.2 and 0.5 were checked;
  the certificate is per case, not monotone by proof), the note 2 estimator with the stiff controller, the
  formation error is ultimately bounded for hidden intervals of any length (Theorem 1 + C13; numerical
  certificate of the learned critic, regional). The paper controller is covered for follower 3, and for both
  followers in the noise-free case.
- **The ζ-only worst case cannot show C1's benefit**: with arbitrary acceleration changes, C1's bounds exceed
  note 2's (the extra state $\hat a$ can be driven the wrong way). Done since (D68): Theorem 2' (§5.1) with a jerk
  bound shortens C1's $T_{\min}$ to 0.3-0.7 s but does not shrink its worst-case size; the benefit is stated by
  Proposition 3 (§5.2, slowly varying acceleration).
- Formation bounds 2-8.5 m per axis remain loose against 0.3-0.7 m simulated (L4).
- **Noise-bound inconsistency to settle:** §6 uses $\bar w=1.26$ m (11° at 5.24 m), C13 (D60) 0.47 m (5° at
  $\sqrt{18}$ m). One bounded-noise assumption must be fixed for the paper.

Remaining routes, in order: (i) Theorem 2' for C1 under a jerk bound; (ii) a tighter visible-velocity bound
(the $\zeta/\lambda$ term and the adaptive gain $\hat\zeta$, which the bound ignores); (iii) a probabilistic
$\bar w$ (§7 (b)).

### 7.2 The formation check under the D69 noise versions (2026-12-01, D70)

`results/phase3/proof/formation_d69.txt` (T = 3 s; worst case $\bar w$ = 1.26 m, 11°; typical = §7.1 bound with
$\bar w$ = 0.09 m (1° residual bias, Prop. 4) plus 3σ per axis of the stationary stage-2 noise response,
σ_w = 0.262 m: note 2 (0.080 m, 0.054 m/s), C1 (0.093, 0.103)):

| Case | Paper (q 10) | Stiff (q 160) |
|---|---|---|
| worst case 11°, any estimator, ζ 0.2 or 0.5 | no | no |
| typical, ζ 0.2, note 2 (0.61 m, 0.89 m/s f2) | f2 ≤ 6.7 m, f3 ≤ 6.2 m | f2 ≤ 4.8 m, f3 ≤ 3.6 m |
| typical, ζ 0.2, C1 (1.16, 1.51 f2) | no | f2 ≤ 8.6 m, f3 ≤ 7.2 m |
| typical, ζ 0.2, C1 under J (Thm 2') | no | no |
| typical, ζ 0.5, note 2 (0.84, 1.82 f2) | no | f3 only ≤ 7.1 m |
| typical, ζ 0.5, C1 | no | no |

**What the paper can claim.** Proved: estimation boundedness for any hidden length and any leader (Theorems 1,
2, 2'). Proved for typical noise (3σ envelope, not worst case): the formation bound at ζ 0.2 (note 2 estimator:
both controllers; C1: stiff controller). Simulation only: formation at ζ 0.5, and anything under worst-case 2σ
noise. **ζ 0.5 is limited by the controller, not the noise**: even with exact estimates the paper controller's C13
bound at ζ 0.5 is 2.6 m (f2) / 4.2 m (f3), and the velocity bound of either estimator exceeds what C13 certifies.
Remaining routes (not pursued now): a tighter visible-velocity bound using the adaptive gain $\hat\zeta$; a
less conservative certificate than C13 (L4).

## 8. Status of the open items

| Item (source) | Status |
|---|---|
| √3 factor in 3-D (note 2 §3.2, §8) | **Closed** (Kronecker structure, §2) |
| Rotation composition in Lemma 1 (note 2 §8) | **Closed** (§2: Milnor 1976 + Cheeger-Ebin Cor. 1.35 / do Carmo Ch. 10 Prop. 2.5, numbers as cited by two papers; read once in a library copy) |
| Mixed-unit norm (note 3 §2.2) | **Closed** (physical norm, §3.1) |
| Reset at re-acquisition (note 3 §2.4) | Used as non-expansive; carrying $\tilde r=0$ into the recursion would tighten (§7 (a)) |
| UWB sampling (note 2 §5) | **Closed** ($\bar VT_s$ in $\bar w$) |
| Calibration convergence (A4) | **Closed** (§2.1, Prop. 4): exact error formula (N5.7); worst case κ(θ_n + e₂) + ‖φ_b‖δ, typical 0.65° → 0.25°; the along-line-of-sight term is first order only |
| Bounded-noise model (A3) | **Decided** (D69): theorems for any $\bar w$; worst-case numbers at 2σ (11°); typical version = 1° residual + 3σ filtered noise (§7.2) |
| Formation corollary (§7) | **Partly closed** (§7.1): ζ = 0.2, $\bar w\le0.47$ m, note 2 estimator, stiff controller (paper controller f3 / noise-free); open for ζ 0.5 and for C1 (Theorem 2' (§5.1) does not shrink C1's worst case; C1's gain is Proposition 3); consistency check (§7 item 2) still open |
| Theorem for B-route acceleration jumps | Covered: both theorems use zeta only |
