# Phase 3 maths note 4: leader-acceleration model in the estimator (option C1)

Written 2026-11-30. Purpose: explain the maths of C1 **before** any code (rule 8) and list the choices to confirm.
Builds on note 2 (two-stage hidden estimator, (N2.1)-(N2.9)). Labels: **[Paper]**, **[Ours]**, **[Derived]** (our
algebra; gains checked numerically), **[Eng]**, **[Example]** (formula values, not results).

## 0. Summary

1. **Why.** Diagnostic D61 (A5, zeta 0.5, 5 seeds): with the leader's acceleration removed, the extra formation error
   falls from 0.38-0.48 m to 0.07-0.08 m; with the UWB noise removed it only falls to 0.33-0.46 m; the velocity
   error inherited from the visible period is ~0.02 m/s. The leader's acceleration causes ~85-95 % of the
   gap-induced formation error. Our estimator assumes a constant-velocity leader while hidden; C1 removes that.
2. **What changes.** (i) While visible, a small filter estimates the leader's acceleration a_i (the base observer
   and the controller are untouched). (ii) Stage 1 predicts with that estimate (optionally fading it out) instead of
   a_i = 0. (iii) Stage 2 becomes a third-order observer on z with states (r, v, a_i).
3. **Theorem.** Still holds under the existing Assumption 1 (||a_i|| <= zeta) alone, with no limit on the hidden
   time; a jerk bound ||a_i_dot|| <= J is optional and only sharpens the constants.
4. **Price.** A third-order observer passes ~1.6-2.6x more UWB noise into the velocity (0.054 -> 0.088-0.142 m/s
   RMS per axis at omega 1.5). The net effect has to be measured; the diagnostic says the acceleration term is the
   larger one.
5. **Error found in note 2 (E30).** The acceleration term of B_v in (N2.5) is 2 zeta/omega, not 0.736 zeta/omega.

## 1. Set-up

Same symbols as note 2 §1. Dynamics r_dot = v, v_dot = a_i - a_j; a_j (follower, known: thrust and attitude,
i.e. the IMU) is already used exactly. New:

| Symbol | Meaning | Shape | Units |
|---|---|---|---|
| $\hat a$, $\tilde a=a_i-\hat a$ | leader-acceleration estimate and its error | (3,) | m/s^2 |
| $J$ | optional jerk bound, $\|\dot a_i\|\le J$ (Assumption 1', [Ours]) | scalar | m/s^3 |
| $v_m=x^*\dot e$ | relative velocity from the camera while visible (D15) | (3,) | m/s |
| $\omega_v$ | speed of the visible-mode acceleration filter | scalar | 1/s |
| $\omega,\ \omega_a$ | stage-2 poles: $(s+\omega)^2(s+\omega_a)$ | scalar | 1/s |
| $\lambda$ | fade rate of $\hat a$ in stage 1 ($\lambda=0$: hold) | scalar | 1/s |

**[Example]** Leaders in our simulator. Scenario A (`ManoeuvringLeader`): sums of sinusoids at 0.03-0.15 Hz, so
J <= zeta * 0.94 rad/s (smooth). Scenario B routes (`WaypointLeader`): the acceleration **jumps** by V^2/rho at
line/arc junctions (J unbounded). A tests the benefit, B tests the theorem's "zeta only" case.

## 2. Visible mode: acceleration filter [Ours]

Runs next to the base observer (6) [Paper]; its output is used only when the leader is lost:

$$
\dot{\bar v}=\hat a-a_j+k_1(v_m-\bar v),\qquad \dot{\hat a}=k_2(v_m-\bar v),\qquad k_1=2\omega_v,\ k_2=\omega_v^2 .
\tag{N4.1}
$$

Errors [Derived]: $\tilde a/\dot a_i=(s+2\omega_v)/(s+\omega_v)^2$, worst-case gain $2/\omega_v$, so
$\|\tilde a\|\le 2J/\omega_v$ after the transient; with a jump of size $\Delta$ in $a_i$ the error is $\le\Delta$
and decays at rate $\omega_v$. Uses the camera velocity, the same signal the base observer uses.
**Caveat:** our camera has no noise (L2), so (N4.1) is optimistic; see §7, check K-c.

## 3. Stage 1: prediction with the acceleration estimate [Ours]

$$
\dot{\hat r}=\hat v,\qquad \dot{\hat v}=\hat a-a_j,\qquad \dot{\hat a}=-\lambda\hat a .
\tag{N4.2}
$$

Velocity drift [Derived], with $\tilde a_0$ the error at the start of the gap:

- note 2 (constant velocity): $\|\tilde v(\tau)\|\le\|\tilde v_0\|+\zeta\tau$;
- (N4.2), $\lambda=0$, with J: $\|\tilde v(\tau)\|\le\|\tilde v_0\|+\|\tilde a_0\|\tau+\tfrac12J\tau^2$;
- (N4.2), any $\lambda$, zeta only: $\|\tilde a(\tau)\|\le\zeta(1+e^{-\lambda\tau})$, so never more than 2x note 2's
  drift; the fade keeps a stale estimate (leader stopped turning) from acting for long.

**[Example]** A5, zeta 0.5, J <= 0.47, tau_c 0.57 s, $\tilde a_0\approx0$: drift 0.08 m/s vs 0.28 m/s now.

## 4. Stage 2: third-order observer on z [Ours]

$$
\dot{\hat r}=\hat v+L_1y,\quad \dot{\hat v}=\hat a-a_j+L_2y,\quad \dot{\hat a}=L_3y,\qquad y=z-\hat r,
\tag{N4.3}
$$

with $s^3+L_1s^2+L_2s+L_3=(s+\omega)^2(s+\omega_a)$. A constant leader acceleration then gives **zero** steady
error (note 2's stage 2 leaves $\zeta/\omega^2$ in position and $\sim\zeta/\omega$ in velocity).

Gains [Derived; impulse-response integrals computed numerically, `sigma_w` 0.262 m, T_s 0.05 s]:

| Design | noise RMS r (m) | noise RMS v (m/s) | a_i -> v worst | a_i -> r worst | jerk -> v worst |
|---|---|---|---|---|---|
| note 2, omega 1.0 | 0.066 | 0.029 | 2.00 | 1.00 | (unbounded) |
| note 2, omega 1.5 (current) | 0.080 | 0.054 | 1.33 | 0.44 | (unbounded) |
| (N4.3) omega 1.0, omega_a 1.0 | 0.084 | 0.078 | 1.68 | 0.54 | 3.00 |
| (N4.3) omega 1.5, omega_a 1.5 | 0.103 | 0.142 | 1.12 | 0.24 | 1.33 |
| (N4.3) omega 1.5, omega_a 0.75 | 0.093 | 0.103 | 1.40 | 0.36 | 2.22 |
| (N4.3) omega 1.5, omega_a 0.5 | 0.090 | 0.088 | 1.57 | 0.44 | 3.11 |
| (N4.3) omega 2.0, omega_a 0.5 | 0.101 | 0.123 | 1.27 | 0.28 | 2.25 |

What the table shows:
- **Worst case with zeta only** (any leader, incl. the B routes' jumps): (N4.3) is about as good as note 2's
  stage 2 (1.1-1.6 vs 1.33). So the bound for hidden periods of any length survives without a new assumption.
- **Typical case** (slowly turning leader, frequency nu << omega): note 2 leaves ~2 zeta/omega in the velocity,
  (N4.3) ~ nu L_1 zeta / L_3, e.g. 3 nu zeta/omega^2 for equal poles: for nu = 0.3-0.5 rad/s and omega 1.5,
  **2-3x smaller** [Derived, small-frequency approximation].
- **Noise** grows 1.6-2.6x. A slower acceleration pole (omega_a < omega) buys most of it back at a modest cost in the
  worst case. omega and omega_a are tuned in simulation, as omega was (D56-D58), including smoothness (D57).

## 5. Switch time and handovers

- **tau_c.** Stage 1 now drifts like $\tilde a_0\tau^2/2+J\tau^3/6$ instead of $\zeta\tau^2/2$, so it stays good for
  longer; (N2.8)'s analogue is $J\tau_c^3/6=N_3$ ($N_3$ = (N4.3) position noise floor), i.e. $\tau_c=(6N_3/J)^{1/3}$
  (~1.1 s for J 0.47, N_3 0.09 m). This needs a design J, as (N2.8) needs zeta. Alternative: sweep tau_c directly.
- **Visible -> hidden:** $\hat r\leftarrow x^*s$, $\hat v$ from the base observer (as now), $\hat a$ from (N4.1).
- **Hidden -> visible:** base observer as now; (N4.1) restarts with $\bar v\leftarrow v_m$, $\hat a$ kept.
- The controller still gets the base observer's $\hat v$ while visible, so the 'always' baseline runs (D62) stay valid.

## 6. Theorem shape (update of note 2 §5.2)

Same recursion (N2.9): hidden intervals of any length give an error linear in the starting error plus a constant;
(N4.3) is a stable linear system driven by bounded a_i (or J) and w. Constants change: $H(X)$ now includes the
3-state transient, and $B$ uses the table above. Main statement with zeta only; a remark with J.
Stage-2 never worse than stage 1 (M2) must be re-checked for (N4.3): kernels can overshoot for third-order systems.

## 7. Plan (rule 4, one component at a time)

1. This note confirmed (choices below). Fix E30 (note 2 (N2.5), `ball_bounds` + test).
2. `acceleration_filter.py` (N4.1) + tests: constant acceleration exact; sinusoid within 2J/omega_v; jump decays.
3. Hidden estimator with (N4.2)-(N4.3) as a new class next to the current one (kept for the ablation) + tests:
   constant leader acceleration exact in both stages; gains vs the table; noise floor vs Monte Carlo (as M1).
4. Switched estimator and simulator: estimator state grows from 7 to 10 (+ a_hat) or (N4.1) kept outside the
   integrated state; the Phase 1 reproduction test must still pass to 1e-12.
5. Validation: rerun the D61 diagnostic with the new method (the acceleration share should shrink); open-loop
   check against the bounds; B2T (leader jumps) as the stress test.
6. Tuning on seeds 0-4 (A2, A5, B1T, B2T): omega, omega_a, lambda, tau_c; smoothness (D57 metrics).
7. D60 robustness rerun (stiff controller, zeta 0.5), 5 seeds.
8. Final statistics: 'ours' and 'no_calib' on seeds 100-129 (D62); significance tests.

## 8. Choices to confirm (user)

| # | Choice | Options | Proposal |
|---|---|---|---|
| K-a | Stage-2 design | equal poles (s+omega)^3, or slower acceleration pole omega_a < omega | slower pole, omega_a swept (0.5, 0.75, 1, omega) |
| K-b | Fade in stage 1 | hold (lambda 0) or fade | sweep lambda in {0, 0.2, 0.5} 1/s |
| K-c | Camera noise for (N4.1) | none (as now) or a check with noisy e_dot | one robustness check with noisy e_dot |
| K-d | Current estimator | replaced, or kept as the ablation 'ours_cv' (constant-velocity leader) | kept as the ablation |
| K-e | Theorem | zeta only (main) + J remark, or J as a main assumption | zeta only + J remark |
| K-f | tau_c rule | (N2.8) analogue with a design J, or tuned directly | analogue rule, checked against a sweep (as D55) |
