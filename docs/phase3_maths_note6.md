# Maths note 6 — Kalman filter baseline (Phase 3, D72)

Status: proposal, 2026-12-01. Labels: [Paper] base paper, [Eng] engineering decision, [Ours] contribution,
[Derived] derived here, [Std] standard textbook result.

## 1. Why this baseline

The first question a reviewer in estimation or tracking will ask is: "why not a Kalman filter that fuses the camera,
the UWB and the IMU?" Our original plan already required it (research log, "Baselines first ... Kalman filter
with UWB/IMU"; paper outline Sec. VII), but the final statistics (D62) only had trivial baselines:

| Method | What it is | Uses UWB while hidden |
|---|---|---|
| always | reference run, leader never lost | — |
| frozen | estimate held during the gap | no |
| predict | camera-only prediction with the follower IMU (stage 1 only). This is what the closest related work does: A7 bridges detection dropouts with a constant-velocity Kalman filter that has no measurement during the gap | no |
| **kf** (new) | Kalman filter, constant-acceleration model, fuses camera (when visible) + UWB (always) + IMU (input) | yes |
| **kf_cv** (new) | the same filter with a constant-velocity model | yes |
| ours / ours_c1 | note 2 / note 4 switched estimator | yes |

The new baselines get **the same information as ours**: the same sensors, the same bias-corrected UWB position (N2.1)
(our calibrator, so that the comparison isolates the estimator), and the sensor noise levels (an advantage for the KF).
They run in the same 30-seed set-up (D62), so nothing already computed is redone.

## 2. Model [Std]

Variables (all in the virtual frame, axes of the inertial frame, as the base observer):

| Symbol | Meaning | Shape | Units |
|---|---|---|---|
| r = {}^v q_ij = x* (e + s*) | leader marker centre relative to the follower (footnote 1 of the paper draft) | 3 | m |
| v = ṙ = v_ij | relative velocity | 3 | m/s |
| a = a_i | leader acceleration | 3 | m/s² |
| u = −g e3 + R_j f_Tj e3 / m_j | minus the follower's acceleration (thrust and attitude: what the IMU measures), as (N2.2) | 3 | m/s² |
| q_J | power spectral density of the leader's jerk (white-noise model) | scalar | m²/s⁵ |
| q_a | PSD of the leader's acceleration (constant-velocity variant) | scalar | m²/s³ |

**kf (constant acceleration, white jerk):** x = [r; v; a] ∈ R⁹,

    ṙ = v,   v̇ = a + u,   ȧ = w_J,   E[w_J(t) w_J(s)ᵀ] = q_J I3 δ(t − s).                        (N6.1)

**kf_cv (constant velocity, white acceleration):** x = [r; v] ∈ R⁶,  ṙ = v,  v̇ = u + w_a,  E[w_a w_aᵀ] = q_a I3 δ.

The leader of the simulation does not follow either model: its acceleration is bounded by ζ and smooth. That
mismatch is normal for a Kalman filter and q is tuned for it (§6).

## 3. Prediction [Std]

The mean follows (N6.1) without noise, inside the simulator's RK4 step (u is the same thrust vector the other
estimators use). The covariance P is propagated once per step h with the exact discretisation (Kronecker with I3, per axis):

    CA:  F = [[1, h, h²/2], [0, 1, h], [0, 0, 1]],
         Q_d = q_J [[h⁵/20, h⁴/8, h³/6], [h⁴/8, h³/3, h²/2], [h³/6, h²/2, h]]                      (N6.2)
    CV:  F = [[1, h], [0, 1]],   Q_d = q_a [[h³/3, h²/2], [h²/2, h]]

    P ← F P Fᵀ + Q_d.

(N6.2) is the integral ∫₀ʰ e^{As} G q Gᵀ e^{Aᵀs} ds for the chain of integrators. The unit tests check it against
Van Loan's matrix-exponential method, so the formula does not rest on a citation.

## 4. Measurements

**(K1) Camera, while visible [Eng]:** y_c = [x* (e + s*); x* ė] = [r; v] + n_c, R_c = diag(σ_cp² I3, σ_cv² I3).
Sampled at f_c = 50 Hz. The simulated camera is exact (D15), so σ_cp = 0.02 m and σ_cv = 0.05 m/s only set how
strongly the filter trusts it. Revisit them together with the camera-noise check (K-c).

**(K2) UWB, always (20 Hz):** y_u = z = d b_c (N2.1) = r + w, with

    R_u(z) = σ_d² ℓℓᵀ + |z|² (σ_θ² / 2) (I3 − ℓℓᵀ),   ℓ = z / |z|.                                 (N6.3)

[Derived] To first order, z = (|r| + ν) exp(sk(φ̃)) ℓ ≈ r + ν ℓ + |r| (φ̃ × ℓ):
- the range error ν (std σ_d) lies along the line of sight;
- the direction error φ̃ ⟂ ℓ has per-axis std σ_θ/√2 in each of the two perpendicular directions (uwb.py
  convention), so the sideways covariance is |r|² σ_θ²/2 (I − ℓℓᵀ);
- the cross term is zero because ν and φ̃ are independent;
- |r| is replaced by |z| (the filter does not know r); the error of doing so is second order.

What (N6.3) leaves out:
- the residual bias after calibration (≈ 0.25° in steady state, Prop. 4: small against σ_θ = 5°);
- the non-line-of-sight errors (zero in the D62 set-up).

At the follower distance |Δ| = 4.24 m: 0.10 m along the line of sight, 0.26 m per sideways axis. The KF can therefore
use the range more strongly than our isotropic ω, which is one genuine advantage it has.

**Update [Std]** (Joseph form, numerically safe), for y = H x + n, n ~ (0, R):

    S = H P Hᵀ + R,  K = P Hᵀ S⁻¹,  x ← x + K (y − H x),  P ← (I − K H) P (I − K H)ᵀ + K R Kᵀ.     (N6.4)

Missing measurements are simply skipped. This is Kalman filtering with intermittent observations (B3, Sinopoli et
al. 2004). The KF needs no mode switch, no τ_c and no handover rule.

## 5. Interface with the controller (the same as ours)

- **While visible:** the controller gets [e, v̂_obs] from the camera and the base observer (6), exactly as in the
  paper and in ours. The KF runs in the background and does not touch the controller. So the 'always' runs are the
  same for every method and are not rerun.
- **While hidden:** the controller gets e_hat = r̂/x* − s* and v_hat = v̂ from the KF.
- **Hidden → visible:** e_hat is replaced by the camera value. The observer's v̂ starts from the KF velocity, as ours
  starts from its hidden estimate. ζ̂ is frozen while hidden, as in ours.

Differences from ours, so that the result can be interpreted:
1. The KF fuses UWB from τ = 0. Its gain grows as its covariance grows, a "soft" stage switch (note 2 §3.5 [Eng]).
   Ours predicts until τ_c, then corrects with a fixed gain ω.
2. The KF weights the range and the direction differently (N6.3). Ours uses an isotropic gain.
3. kf estimates the leader acceleration from the camera velocity, the analogue of C1's filter (N4.1).
4. **Velocity at the start of a gap:** the KF's v̂ comes from fusing the camera velocity x* ė. Ours hands over the
   base observer's v̂, and C1 likewise. If this gives the KF an advantage, it is a finding about our design:
   handing over C1's v̄ (N4.1) would be the fix.
5. The KF has no guarantee in closed loop: its gains vary in time and its model is wrong for the true leader. Ours
   has Theorems 1, 2, 2' (note 5). This is the paper's argument. The KF comparison shows what the guarantee costs
   or gains in performance.

### 5.1 Observation after building: the update steps the estimate (2026-12-01)

A discrete Kalman update (N6.4) moves the estimate in a jump at every UWB sample (20 Hz). While hidden, the
controller sees these jumps as steps in its input. Ours injects the same held measurement through a continuous gain
(stage 2 is integrated), so its input moves smoothly.

First smoke run (A2, follower 2, seed 0, 12 s, q 0.04):

| | Value |
|---|---|
| Estimation error while hidden, kf | 0.17 m |
| Estimation error while hidden, kf_cv | 0.21 m |
| Command-rate RMS while hidden, KF | 15–17 N/s |
| Command-rate RMS while hidden, ours (ω 1.5, D57) | about 1.4 N/s |
| Body-rate RMS while hidden, KF | 0.15 rad/s |

This is a property of the standard discrete filter, not a bug, so the baseline stays as specified and the
smoothness metrics (D57) are reported for every method. A reviewer could object that a practitioner would smooth
the update. That variant would spread each correction over one sample period, a continuous-time Kalman-Bucy update
with a held measurement. It is a possible extra ablation if the formation results are close.

## 6. Tuning (the same budget as ours) [Eng]

- Process noise: q_J (kf) and q_a (kf_cv), each on the grid {0.004, 0.013, 0.04, 0.13, 0.4}.
  - The grid is centred on ζ² × 1 s = 0.04: an acceleration of size ζ that changes over about 1 s.
  - Swept with `scripts/sweep.py` on the tuning set used for ω (D56): seeds 0–4; scenarios A2, A5, B1T, B2T;
    followers 2 and 3; ζ 0.2; paper controller.
- Selection: the same criterion as ω (D58): the extra formation error, with the estimation error and the smoothness
  checked.
- Measurement noise: from the sensor values (σ_d 0.10 m, σ_θ 5°), known to the filter.
- Initial state: r and v from the first camera frame, a = 0; P₀ = diag(0.1² I3, 0.2² I3, ζ² I3) [Eng].
- Test seeds 100–129 are used only for the final statistics, as for every other method.

## 7. Checks before the runs (working rule 4)

| ID | Check |
|---|---|
| T-K1 | (N6.2) equals Van Loan's exp([[−A, GqGᵀ], [0, Aᵀ]] h) result, CA and CV, to 1e-12 |
| T-K2 | (N6.3) matches the sample covariance of z from `UWBSensor.measure` (10⁵ draws), within Monte Carlo error |
| T-K3 | Open loop, leader generated by the model (N6.1): normalised estimation error squared (NEES) averages ≈ 9 (CA) / 6 (CV) over 200 runs with gaps. This checks filter consistency |
| T-K4 | Full visibility: the closed loop with the KF equals 'always' exactly (the controller never sees the KF) |
| T-K5 | kf_cv, isotropic R, steady state: the gain gives a second-order error polynomial s² + L1 s + L2 with the L1, L2 of the algebraic Riccati equation (sanity check against note 2 stage 2) |
| T-K6 | Closed loop, one seed, A5: the KF stays finite and its covariance is consistent with its error while hidden |

## 8. What the paper will say (filled in after the runs)

"Against a tuned Kalman filter that fuses the same camera, UWB and IMU data (constant-acceleration and
constant-velocity models, process noise tuned on held-out seeds as for our method), the proposed estimator achieves
[X] (Wilcoxon, Holm-corrected, 30 seeds) and, unlike the Kalman filter, comes with a guarantee for any gap length
(Theorems 1-2)."

If the KF is better, the paper reports that honestly. The method then has to change (for example: hand over v̄, or
use an anisotropic gain), or the contribution has to be framed around the guarantee.
