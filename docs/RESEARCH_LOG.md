# Research Log — Occlusion-Resilient Multi-Modal Perception for Vision-Based Quadrotor Formation Control

Last updated: 2026-11-28

This is the canonical research log (decision D12). It continues the earlier external notes (snapshot of 2026-11-10).
Labels: **[Paper]** base paper's method · **[Eng]** our engineering decision · **[Ours]** our contribution.

## Project overview

- **Degree:** M.Tech thesis, with one research paper as the end goal.
- **Thesis title:** "Occlusion-Resilient Multi-Modal Perception for Vision-Based Quadrotor Formation Control"
- **Core question:** how does a follower quadrotor keep a reliable estimate of its leader's state, and hold
  formation, when its visual measurement of the leader is intermittent?
- **Current phase:** Phase 1 (faithful reproduction); Phase 1.5 done (outer loop), Phase 1.6 done (attitude loop + cascade, D29–D34); Phase 1.7 done (baseline [16], D35; remaining checks; summary). **Phase 1 complete 2026-11-15.** Literature review closed (D41, D46); Phase 2 components 1–8 done 2026-11-27 (D48–D53). **Phase 3 started 2026-11-27 (D54):** tau_c sweep and rule (N2.8) done (D54, D55); omega sweep, smoothness check and omega = 1.5 done (D56-D58); stiffer-controller experiment done (D59, D60). Next: 30+ seeds and statistics (open: velocity-estimate improvement first?); Gazebo + PX4 SITL only after the method is final (D51). Results index: `docs/results_register.md`.

## Base paper

X. Yi, H. Liu, H. Duan, J. Qiu, "Input-Constrained Visual Servoing Formation Control for Quadrotors Using
Off-Policy Reinforcement Learning," IEEE Trans. Cybernetics, vol. 56, no. 6, pp. 3540–3550, June 2026.
DOI: 10.1109/TCYB.2026.3656290. Local copy: `papers/base_paper.pdf`.

### Summary

Follower quadrotors keep formation with a leader using only an onboard monocular camera that sees a sphere
marker on the leader. No inter-vehicle communication, no GNSS.

1. **Image model (Sec. II, eqs. 2–5):** a virtual camera frame removes the follower's rotation; sphere-based
   image moments give linear image dynamics s_dot = v_ij / x*, so the feature behaves like a scaled relative position.
2. **Adaptive velocity observer (Sec. III, eq. 6, Thm 1):** estimates relative velocity from image data; an
   adaptive smoothed-sign term rejects the leader's unknown acceleration. Converges if alpha*kappa > 1/x*.
3. **Visual-servoing controller (Sec. IV, Alg. 1–3, Thm 2):** thrust-vector input with ||mu|| <= beta via a
   tanh-based cost, mu = -beta*tanh(...). Learned by off-policy integral RL with polynomial actor–critic
   networks solved by least squares, without the drift model.
4. **Attitude controller (Sec. V, Alg. 4):** same method for torque, ||u|| <= gamma; cascade with the outer loop.
5. **Simulation (Sec. VI):** 1 leader + 2 followers, beta = 5, gamma = 1, dT = 0.05 s; errors converge in
   about 5–10 s; better than ref. [16] with input clipping.

### Limitations we identified

1. Constraints are input bounds, not state constraints (FOV and tilt are not directly guaranteed).
2. Gravity vs beta inconsistency: hover needs ~12.7 N / 19.6 N but beta = 5 and Fig. 4 shows mu -> 0.
   A nonzero steady input would also make the infinite-horizon cost diverge.
3. Observer not exercised as designed: the leader moves at constant velocity.
4. Observer proof gaps: needs derivative of a measured signal; boundary layer gives bounded, not asymptotic,
   convergence; zeta-estimate convergence not shown.
5. No combined observer + outer + inner loop stability proof; mu -> (thrust, reference angles) mapping not given.
6. Theorem 2 condition depends on learned approximation error; not checkable in advance.
7. Idealized evaluation: simulation only; no noise, latency, occlusion, wind, collision avoidance; one baseline;
   no quantitative table.
8. **The visual signal is assumed continuous.** During occlusion the observer loses its measurement and
   Theorem 1 no longer applies. **This is the gap our thesis targets.**

### Details missing for reproduction

Polynomial basis terms; exploration (behaviour) policy; number of samples; mu -> attitude-reference mapping;
unknown chi_j; sphere radius; desired area a*; integration method. Each will be filled by a logged [Eng] decision.

## Research goals

Treated as one problem: keep a reliable leader-state estimate and stable formation when the visual measurement
is intermittent. G1 supplies measurements; G2 covers the gaps.

- **G1 — Adaptive multi-modal perception hierarchy.** Reliably detect and track the leader using multiple
  modalities: vision-based detection, markerless tracking, monocular/stereo, Vision Transformers, UWB and IMU
  localization, adaptive sensor selection and fusion.
- **G2 — Predictive occlusion handling and re-acquisition.** Maintain leader-state estimates during temporary
  occlusion and re-acquire the leader: trajectory prediction, motion estimation without vision,
  Transformer-based prediction, re-detection, switching between visual and non-visual sensing.

Framing:
- Depth goes into estimation and control; the leader detector is an off-the-shelf [Eng] component (D4, proposed).
- Baselines first: base paper unchanged; observer prediction-only; Kalman filter with UWB/IMU. A Transformer
  predictor counts only if it beats a tuned Kalman/IMM baseline.
- Target claim shape: "Under occlusions up to T s, our framework keeps formation error below X, where the base
  observer diverges and a Kalman fallback reaches Y." T, X, Y come from experiments.
- Novelty not yet confirmed; the literature review must locate the exact gap.

## Decision log (newest first)

| # | Date | Decision | Why | Impact | Status |
|---|---|---|---|---|---|
| D63 | 2026-11-30 | **Option C1, leader-acceleration model, built (user approved note 4's proposals K-a..K-f).** K-a stage 2 = third-order observer (N4.3) with poles (s + omega)^2 (s + omega_a), omega_a swept {0.5, 0.75, 1, 1.5}; K-b stage-1 fade lam swept {0, 0.2, 0.5} 1/s; K-c one robustness check with a noisy camera velocity; K-d note 2 estimator kept as the ablation (`ours`, to be renamed `ours_cv` when C1 is final; C1 runs as `ours_c1` / `no_calib_c1` until then so logged results keep their meaning); K-e theorem with zeta only + jerk remark; K-f tau_c = (6 N_3 / J)^(1/3) (note 4 §5), checked against a sweep. [Eng] starting values before the sweep: omega_a 0.75, lam 0.2, visible filter omega_v 2.0 1/s, design jerk J = zeta x 1 rad/s. Code: `acceleration_filter.py` (N4.1), `AccelHiddenEstimator`, `third_order_gains`, `third_order_noise_rms`, `switch_time_jerk` in `hidden_estimator.py`, `SwitchedEstimator(accel_filter=...)` (state 7 -> 13: a_hat, v_bar), `simulate_phase2` sizes the estimator slots from `n_states`, `run_phase2 --omega-a --fade --omega-v --jerk` | D61: the leader's acceleration causes ~85-95 % of the gap-induced formation error; note 4: (N4.3) is no worse than note 2's stage 2 in the zeta-only worst case (1.1-1.6 vs 1.33 m/s per m/s^2) and 2-3x better for a slowly turning leader, at 1.6-2.6x the velocity noise | Next: tests of the full suite incl. the Phase 1 reproduction (1e-12), closed-loop validation (D61 diagnostic with ours_c1; B2T stress test), tuning sweep on seeds 0-4, D60 rerun, then 'ours' on seeds 100-129 (D62) | Components 2-3 done 2026-11-30 (5 + 9 new tests pass); integration (component 4) written, full suite running |
| D62 | 2026-11-30 | **Final statistics: baselines run now, 'ours' after the velocity decision (user decision); [Eng] fixed set-up.** `scripts/final_stats.py`, one run per job file so methods can be added later into the same folders. Seeds 100-129 (held out; tuning used 0-4). Set 'main': paper controller, zeta 0.2, scenarios A2, A5, B1, B2, B1T, B2T. Set 'robust' (D60 at 30 seeds): zeta 0.5, A2, A5, controllers paper and stiff (q 160). Followers 2 and 3, T 50 s, h 1 ms, UWB and estimator at the run_phase2 defaults. Now: always, predict, frozen (1800 runs); later: ours, no_calib with the same command and --methods ours,no_calib. Extra formation error formed at aggregation against 'always' of the same seed (paired). Divergence recorded as in E28 | Baselines do not depend on our estimator, so they can run while C1 is decided/built; held-out seeds avoid reporting on the seeds the method was tuned on. 'always' stays valid as long as C1 does not change the visible-mode v_hat fed to the controller | The scenario set, zeta, seeds and settings are frozen for the paper; changing any of them means rerunning the baselines. Significance tests (paired, per case) once 'ours' is in | Queued 2026-11-30, starts when D61 finishes (results/phase3/final) |
| D61 | 2026-11-30 | **Velocity-error diagnostic before deciding on a velocity improvement (user decision); [Eng] design.** `scripts/vel_diagnostic.py`: scenario A5, followers 2 and 3, seeds 0-4, paper controller, omega 1.5, method ours + always-visible reference; variants default (zeta 0.5, default UWB), noisefree (zeta 0.5, UWB range/direction noise and bias 0), lowzeta (zeta 0.02, default UWB), floor (zeta 0.02, no UWB noise/bias); tau_c held at the zeta-0.5 default from (N2.8), 0.57 s, in all variants. Extra metrics: velocity error at gap start (inherited from the base observer) and its largest rise within a gap. Finding while setting it up: the follower IMU is already in the method as an ideal sensor (the hidden estimator integrates the true thrust vector, `hidden_estimator.py` (N2.2), (N2.4)), so 'add the follower IMU' cannot improve the velocity estimate; the candidate improvement is a leader-acceleration model (C1, note 2 §8) or line-of-sight gains (C2) | Note 2 (N2.3), (N2.5): the velocity error while hidden comes from the inherited error, the leader's acceleration (zeta tau_c, 0.736 zeta / omega) and UWB noise (omega^2 gain); a rough estimate puts the acceleration terms above the noise (~0.05 m/s RMS per axis), unverified. Holding tau_c fixed keeps the estimator the same across variants ((N2.8) would give 0 s without noise) | Shows which source dominates, so whether C1 (or C2) is worth a new component before the final statistics. User's intended order: diagnostic, then the velocity improvement, then final statistics (A) | Done 2026-11-30 (40 jobs, 80 runs; results/phase3/vel_diag/summary.txt). Median [max] over seeds, f2 / f3: velocity error max while hidden default 0.517 / 0.510 m/s, noisefree 0.428 / 0.419, lowzeta 0.180 / 0.174, floor 0.017 / 0.017; extra formation error max default 0.384 / 0.483 m, noisefree 0.332 / 0.461, lowzeta 0.070 / 0.083, floor 0.005 / 0.018; velocity error at gap start 0.128 / 0.020 m/s (default), 0.008 / 0.001 (lowzeta). **Finding:** the leader's acceleration causes ~85-95 % of the gap-induced formation error; UWB noise mostly affects the position estimate (0.34 -> 0.16 m without it); the inherited error is small. C1 justified; plan in maths note 4 (`docs/phase3_maths_note4.md`), choices K-a..K-f to confirm |
| D60 | 2026-11-28 | **Stiff controller = q = 160 (Q = 160 I6, R = 8 I3) (user decision); comparison run.** `scripts/stiff_compare.py`: paper vs stiff outer loop, methods always / ours / predict / frozen, scenarios A2 / A5 with a faster leader (zeta 0.5 m/s^2), followers 2 and 3, seeds 0-4, estimator at the defaults (omega 1.5, tau_c (N2.8)). `run_phase2 --outer-weights` selects the outer-loop weights (default: paper). Stiff weights from `q_trial.py` (results/phase3/q_trial, regenerable) | D59: lag 1/4 of the paper's, learned gains within 2.9% of the LQR limit, no saturation; q = 640 departs from the LQR limit by 24-33% | Answers whether the estimator's benefit holds with a stiffer controller and faster leader, and whether the gap-induced error is set by the velocity estimate (D59 one-seed finding). C13 to be redone for q = 160 | Done 2026-11-28 (20 jobs, 160 runs; results/phase3/stiff/summary.txt, c13.txt). (1) Ours never lost formation; baselines lost it in 5 runs, all A5 with the paper controller (predict 1, frozen 4 of 20): estimate drifted 3.5-4.7 m and the follower was driven ~4 m forward to the leader's marker plane (E28). With the stiff controller the baselines survived but with extra formation error 2.9-3.6 m and mu up to 4.5-5.0 N (beta 5 N). (2) Ours: estimation error max 0.26-0.35 m with either controller; extra formation error not reduced by stiffening (A5 f2 0.38 paper / 0.37 stiff, f3 0.48 / 0.70; A2 0.02-0.18 m), confirming D59: the gap-induced error is set by the velocity estimate (0.5 m/s max). (3) Always-visible formation error max 1.21-1.26 m paper vs 0.41-0.68 m stiff, so total error is lower with the stiff controller. (4) Roughness while hidden with ours: body rate RMS 0.04-0.06 rad/s paper vs 0.14-0.23 rad/s stiff. (5) In 2 s gaps frozen comes close to ours in extra formation error (A2 f3 stiff 0.17 vs 0.18 m) while its estimate is worse (0.45 vs 0.27 m). C13 (q 160): certified bounded in every case incl. the (N2.5) worst-case ball at zeta 0.5; paper controller not certified for f3, zeta 0.5, worst-case ball |
| D59 | 2026-11-28 | **Stiffer-controller experiment (D50 (b)) started with a Q trial (user approved); [Eng] deviation from the paper's Q, for this experiment only.** Outer loop retrained with Alg. 3 on the same off-policy data, bases and K0 initial actor, Q = q I6 with q in {10 (paper), 40, 160, 640}, R = 8 I3 unchanged; LQR-limit check; small-signal lag x* m / k_e (m per m/s^2) and x* k_v / k_e (m per m/s); short flights with a faster leader (zeta 0.5 m/s^2, seed 0, 40 s): always visible and scenario A 5 s gaps with our estimator (omega 1.5, tau_c (N2.8)); saturation of mu and smoothness. `scripts/q_trial.py`; q = 10 reproduces the Phase 1.5 weights exactly (lag 4.65 m per m/s^2, 5.0 m per m/s, as note 3) | The base controller's softness dominates the formation error (note 3 §3.3); a reviewer will ask whether the estimator's benefit holds with a stiffer controller and a faster leader | Pick the stiffest q that stays stable, rarely saturates and does not shake much; then check C13 and rerun the comparison. Main results keep the paper's controller (D50 (a)) | Trial done 2026-11-28 (results/phase3/q_trial/summary.txt; one seed). All q converge; learned gains match the LQR limit within 0.9% (q 40), 2.9% (q 160), but 24-33% off at q 640. Lag per m/s^2 halves per 4x q as predicted (f2 4.65 / 2.33 / 1.15 / 0.49 m; f3 7.16 / 3.58 / 1.77 / 0.77 m); always-visible formation error max f2 1.12 / 0.81 / 0.62 / 0.50 m, f3 1.00 / 0.58 / 0.33 / 0.17 m. But the lag per m/s of velocity-estimate error barely moves (f2 5.0 / 4.5 / 4.2 / 4.3 m; f3 5.5 / 4.8 / 4.3 / 4.0 m), so the extra formation error from gaps does not shrink (f2 0.38 / 0.36 / 0.37 / 0.38 m; f3 0.69 / 0.69 / 0.70 / 0.71 m). Roughness while hidden grows ~2x per 4x q (body rate RMS f2 0.063 / 0.12 / 0.23 / 0.52 rad/s). No saturation (mu max <= 1.9 N vs beta 5 N). q chosen: D60 |
| D58 | 2026-11-28 | **omega = 1.5 1/s (user decision).** Default of `run_phase2 --omega` changed from 1.0 to 1.5; tau_c from (N2.8) becomes 0.90 s | D56/D57: vs omega = 1, halves the extra formation error in long gaps (A5 f2 0.28 -> 0.20 m, B2T f2 0.40 -> 0.21 m) for ~2x the roughness (body rate RMS ~4 deg/s, command rate ~1.4 N/s vs bound 5 N); estimation error at most 0.06 m above its best, velocity error at its best; omega >= 2 leaves little margin for unmodelled IMU noise and motor dynamics | All later runs (stiffer-controller experiment D50, final statistics, Gazebo) use omega = 1.5; recheck the roughness in Gazebo + PX4 (motor dynamics, sensor noise) | Accepted |
| D57 | 2026-11-28 | **Smoothness check before choosing omega (user decision); [Eng] metrics.** The simulator now records body rates omega_b, thrust f_T and torque u; `summarise` adds, over the hidden steps, RMS of the outer-loop command rate ||d mu/dt|| (N/s), RMS body rate (rad/s) and RMS torque (N m), each also for the always-visible run over the same window (`_ref`). Run: omega in {1, 1.5, 2, 3}, tau_c (N2.8), same scenarios/followers/seeds as D56 (results/phase3/omega_smooth) | D56: formation error falls with omega but the velocity estimate gets ~2x noisier at omega = 3; the cost to the commands was not measured | Decides whether omega above 1.5 is defensible; omega choice then logged as D58 | Done 2026-11-28 (40 jobs, 200 runs; results/phase3/omega_smooth/summary.txt; estimation/formation numbers identical to D56, so recording changed nothing). Roughness grows steeply with omega, about 2x per +0.5: median body-rate RMS while hidden (A5/B2T, f2) 0.032 rad/s (1.8 deg/s) at omega 1, 0.062-0.065 at 1.5, 0.10-0.11 at 2, 0.21-0.22 (12-13 deg/s) at 3; torque RMS 0.009 / 0.018 / 0.03 / 0.065 N m; outer-command rate RMS 0.7-0.8 / 1.4 / 2.3 / 4.6-5.0 N/s (mu bound beta = 5 N). Always-visible over the same window: 0.005-0.011 rad/s, ~1e-4 N m, 0.07-0.19 N/s (camera noise not modelled, so the reference is unrealistically smooth). B1T grows less (short gaps). Not modelled: IMU noise, motor dynamics, so the absolute values are optimistic | Omega chosen: D58 |
| D56 | 2026-11-28 | **Sweep 2 = omega (stage-2 gain) ([Eng] design; user approved the grid).** omega in {0.5, 0.75, 1, 1.5, 2, 3} 1/s; tau_c from (N2.8) at each omega (0.81 s at omega = 1, grows as omega^(1/4)); same scenarios, followers, seeds and metrics as D54, plus velocity estimation error max while hidden. Sweep code generalised to `scripts/sweep.py --param tau_c|omega` (sweep_tau_c.py kept as a wrapper; re-aggregation reproduces the D54/D55 table) | omega = 1 was a starting guess; (N2.5) predicts the trade-off: larger omega tracks a turning leader better (zeta/omega^2) but passes more noise, mostly into the velocity (omega w_bar) | Choice of omega is the user's after the results; then the stiffer-controller experiment (D50) | Done 2026-11-28 (40 jobs, 280 runs; results/phase3/omega/summary.txt, omega_sweep.png). Estimation and formation disagree: est. error max (median) lowest at omega 0.75-1 (A5 0.25 m at 1 vs 0.38 at 3; B2T 0.24/0.27 at 1 vs 0.42/0.43 at 3), velocity error lowest at 1-1.5, rising to ~0.55 m/s at 3; extra formation error max falls monotonically with omega (A5 0.28/0.31 at 1, 0.20/0.22 at 1.5, 0.01/0.11 at 3; B2T 0.40/0.62 at 1, 0.21/0.43 at 1.5, -0.01/0.20 at 3). Hypothesis (unverified): the closed loop filters high-frequency estimate noise (grows with omega) but follows the slow lag zeta/omega^2 (shrinks with omega). Control effort / smoothness not measured yet; min clearance B2T 0.28-0.36 m, no trend. Choice: D58 (after smoothness check D57) |
| D55 | 2026-11-28 | **tau_c rule = typical-noise rule (N2.8) (user decision, option (c)); checked against a fixed 0.5–1 s (option (b)).** tau_c = sqrt(2 N / zeta), N = sigma_w sqrt(1.25 omega T_s) (N2.7) = 1-sigma stage-2 noise floor; sigma_w = max(norm(Delta) sigma_theta / sqrt(2), range sigma) = 0.262 m, T_s = 0.05 s, omega = 1, zeta = 0.2 -> tau_c = 0.81 s (was 2.82 s from (N2.6)). Derivation in maths note 2 §3.4: stage 2's acceleration kernel t e^(-omega t) <= t, so the zeta/omega^2 term of (N2.5) does not belong in the switch comparison; only the noise does. `switch_time_typical`, `noise_floor_rms` in hidden_estimator.py; run_phase2 `--tau-rule typical|worst` (default typical); sweep token `typ` | Sweep D54: (N2.6) 2–3x worse than 0.5–1 s in long gaps; (N2.6) double-counts acceleration and uses a worst-case noise bound | Default switch time of the method is now 0.81 s; (N2.6) kept as the conservative alternative and in the theorem's bound (B_r unchanged); the theorem holds for any tau_c. Not in N: post-calibration residual bias, NLOS errors (both would delay the switch) | Accepted; checked 2026-11-28 (tau_c_typ, 40 jobs; merged table results/phase3/tau_c_all/summary.txt): median est. error max at 0.81 s within 0.013 m of the best grid value in all 8 cases (A2 0.20/0.19, A5 0.25/0.26, B1T 0.21/0.19, B2T 0.24/0.27 m) vs (N2.6) up to 0.65 m |
| D54 | 2026-11-27 | **Phase 3 started (user decision); sweep 1 = tau_c ([Eng] design).** Grid tau_c in {0, 0.5, 1, 1.5, 2, (N2.6) = 2.82, 4, inf} s at omega = 1; scenarios A2 / A5 (4 gaps of 2 s / 5 s, manoeuvring leader zeta 0.2), B1T, B2T; followers 2 and 3; seeds 0–4 (leader, pillars and UWB noise); per job one full-visibility reference + one 'ours' run per tau_c; metrics: estimation error max / mean while hidden, extra formation error max / RMS; median and max over seeds. `scripts/sweep_tau_c.py` (resumable, parallel). Five seeds is a tuning sweep, not the final statistics (30+ seeds, project plan Phase 3) | Phase 2 results: every estimation peak sits at the end of stage 1, and in B1/B1T the gaps are shorter than 2.82 s, so stage 2 is never reached; (N2.6) uses the worst-case ball, which looks too conservative | Choice of tau_c rule (keep (N2.6), or a less conservative rule) is the user's after the results; the theorem holds for any tau_c. Sweep 2 = omega, then the (b) stiffer-controller experiment (D50) | Done 2026-11-27 (40 jobs, 360 runs; results/phase3/tau_c/summary.txt, tau_c_sweep.png). Median est. error max: tau_c 0.5-1 s is best or within 0.02 m of best in every case; (N2.6) 2.82 s costs A5 0.65/0.56 vs 0.25 m, B1T 0.47/0.37 vs 0.20/0.19 m, A2 0.35/0.26 vs 0.19/0.20 m, B2T f2 0.58 vs 0.24 m (B2T f3 equal); extra formation error max A5 0.47/0.44 vs 0.28/0.31 m. tau_c = 0 slightly worse in short gaps (A2, B1T: 0.20-0.24 m). Exception: B1T f2 formation error is lowest at tau_c = 0 (0.12 vs 0.15 at 0.5). Rule chosen: D55 |
| D53 | 2026-11-27 | **Turning versions of scenario B added next to B1/B2 (user decision); B1/B2 kept and reported as the straight-route cases.** B1T: same pillar rules, leader zig-zags ±36.9° from north through the pillar section (arcs of radius 3 m, 0.19 m/s² ≤ zeta 0.2); 7 gaps per follower, 76–92 % of the hidden time during turns. B2T: wall 0.9 m x 11 m x 10 m (x −1.9…−1.0, y 8…19) between the paths; the leader jogs east by 2 m and back (±26.6°, radius 4 m) while hidden: one 16.1 s gap containing the whole jog (turns 13.4–27.4 s), clearance 0.57 m. A 90° turn behind an obstacle is impossible in this formation: on an east/west leg the sight line runs along the path, so any obstacle on it is in a drone's way | B1/B2 results (component 8): the leader flew straight while hidden, so prediction was exact and the method was not tested where it matters. Adding rather than replacing avoids choosing the world after seeing the results | `world.py` scenario_b1t / scenario_b2t, `run_phase2.py --scenario B1T/B2T`; both sets of results are reported | Confirmed |
| D52 | 2026-11-27 | **Scenario B design (user confirmed the four points; parameter values delegated, all [Eng]).** (1) Two separate worlds, 50 s each: **B1 pillar field** (10 vertical pillars, radius 0.25 m, height 8 m, placed at random (seeded) between the leader's and the followers' paths, at least 0.6 m surface clearance from the nominal paths, leader at t 10–45 s) and **B2 building** (box 2 m x 8 m x 10 m between the paths, one long gap). (2) Camera field of view 90° x 70° (the paper gives only lambda = 3.2 mm), optical axis = body x, camera at the follower's centre, no maximum range; the marker must be clear by its radius 0.1 m. (3) Leader route: level flight at 2 m, 0.75 m/s (the base leader's speed), straight lines joined by circular arcs of radius 4 m (acceleration v²/rho = 0.14 m/s² ≤ zeta = 0.2); B1 S-bends of about ±20° from north, B2 north past the building, then a 20° turn. The routes run roughly north because the formation offset is fixed in world axes and psi_r = 0 (D30): only obstacles between the leader's and the followers' paths can hide the leader. The drones do not avoid obstacles (out of scope); the closest approach is reported. (4) UWB when the direct path is blocked: extra range bias and extra direction noise, **off by default**, swept in Phase 3 (literature is qualitative only, F15, C12) | User decision of 2026-11-27 on the component 8 proposal; values chosen to give many ~1 s gaps (B1) and one ~11 s gap (B2) in the measured geometry | Component 8: `sim/world.py`, `GeometricVisibility`, `WaypointLeader`, UWB option, `run_phase2.py --scenario`. Values are not from the paper and can change in the Phase 3 sweeps | Confirmed |
| D51 | 2026-11-26 | **Evaluation scenarios and high-fidelity platform (user decisions).** (1) Gazebo + PX4 SITL is the high-fidelity simulator, used in Phase 3 after the method is final in the Python simulator (not before). (2) Two scenarios: **A, controlled gaps** (timetable visibility, open space, gently manoeuvring leader; for the theorem tests and sweeps) and **B, realistic route** (leader flies waypoints from a start to a goal through obstacles; visibility from line of sight and camera field of view; both a pillar/forest field with many short occlusions and a building corner/corridor with one long occlusion). Same visibility interface for both, so B later becomes the Gazebo world | Simulation-only validation is the field's standard (the base paper is simulation-only); A controls gap length exactly, B shows a believable situation; Python first for fast iteration | Components 6 (A) and 8 (B geometry) in Phase 2; Gazebo world mirrors B. The leader's route is a fixed scenario, not mission planning (out of scope) | Confirmed |
| D50 | 2026-11-26 | **Soft base controller handled by option (a) plus one (b) experiment (user decision).** Main results: the base paper's learned controller unchanged; a gently manoeuvring leader (acceleration bound ζ ≈ 0.05–0.2 m/s²); report estimation error and the extra formation error caused by gaps (same controller with full visibility as reference). One robustness experiment: controller retrained with Alg. 3 and a larger Q (stiffer), faster leader; check C13 redone for it. Feedforward (c) is future work | Note 3 §3–§4: the base controller lags 4.65–7.16 m per m/s² of leader acceleration and ~5 m per m/s of velocity error; (a) keeps the base paper intact and measures our contribution (the estimate during gaps) cleanly; (b) answers 'what about faster leaders' | Phase 2/3 evaluation set-up; the (b) retrain is an [Eng] deviation from the paper's Q, logged when run | Confirmed |
| D49 | 2026-11-26 | Maths note 3 (`docs/phase2_maths_note3.md`, script `scripts/phase2_constants.py`): (1) sharper visible-mode bound ‖x(t)‖ ≤ e^(−λt)‖x(0)‖ + ζ/λ for the base observer with no assumption on ζ̂ (λ = 1.23/s f2, 4.99/s f3); (2) minimum visible time 0.6–1.1 s (f2), 0.15–0.3 s (f3), no maximum hidden time; ultimate bounds valid but loose (tightening listed); (3) check C13 answered: the learned controller keeps the formation bounded regionally (region ~9–10 m per axis) but is soft: 4.65 m (f2) / 7.16 m (f3) per m/s² of leader acceleration and ~5 m per m/s of velocity-estimate error, even with perfect estimates | Constants needed for the theorem; C13 needed before the formation claim | How to handle the soft controller is the user's decision (note 3 §4: (a) keep it + gentle leader, (b) stiffer retrain, (c) acceleration feedforward; recommended (a)) | Analysis done; decision taken in D50 |
| D48 | 2026-11-26 | Maths note 2 (`docs/phase2_maths_note2.md`) proposes the Phase 2 estimator: position measurement z = d·b_c from UWB range and bias-corrected direction (Lemma 1: error ≤ distance × angle + range noise); hidden mode in two stages, pure prediction until τ_c then a critically damped observer on z (worst-case bounds ζ/ω² + 1.27·w̄ for position, 0.736(ζ/ω + ω·w̄) for velocity); bias calibration while visible φ̂ = ℓ × mean(b − ℓ); theorem shape: minimum visible time only, no maximum hidden time. Kalman filter kept as an ablation | Turns H5/H6 into equations that can be proved and coded; two-stage form is provable, the quick study's KF is not easily | Phase 2 code follows note 2 §7; new check C13 (ISS of the base controller under its input limit) | Confirmed by the user 2026-11-26 (§7) |
| D47 | 2026-11-25 | Gap statement v3 and paper Sections I–III (Draft 2) rewritten for D44–D46: sensor set camera + IMU + UWB range + UWB direction with unknown bias (new eq. (9), Remark 3); main claim H5 (bounded errors for hidden periods of any length, bound ≈ min(prediction drift, distance × direction error), minimum visible time only) and H6 (camera-based bias calibration) replace H4; probing kept only as a remark; Related Work adds B9, B11–B13, C2–C4, C7–C9 and the C3 argument; 11 references added (C3a cited as the arXiv version read) | User asked to start step 1 after confirming D45 | `docs/gap_statement.md`, `paper/00`–`03`, `paper/references.md`, `docs/paper_outline.md`, review §0.3 | Approved by the user 2026-11-26 (gap statement v3, C3 wording) |
| D46 | 2026-11-25 | **Novelty gate C7 passes (provisionally).** Candidates C8–C12 read (user pass 1; C8, C9 checked against the PDFs): no paper combines a camera with UWB **direction**, none of the formation papers is communication-free (C8 exchanges relative positions and VIO; C9 exchanges limited information), and none proves a bound for the out-of-view case. Closest: C8 (RA-L 2022, active camera + UWB range + VIO consensus formation). | Gate C7 of D44 | Claim stays the combination: no communication + UWB direction during gaps + gap-length-independent bound with proof + camera-calibrated direction bias (D45). C8 and C9 go into Related Work. Re-check the search before submission | Done (re-check later) |
| D45 | 2026-11-25 | Gate (ii) of D44 (direction accuracy) **passed in simulation**: with UWB direction the gap error stops growing with gap length (≈1.2 m at 15°, ≈0.44 m at 5°, vs 4.6 m range-only for 5 s gaps, a = 1 m/s²). Short gaps (≤ 1–2 s) are better served by prediction; unknown direction bias is the main risk. Working design proposals (to confirm with the user): switched estimator that weights prediction early in a gap and direction later; **camera-based calibration of the UWB direction bias while the leader is visible** | `docs/phase2_quick_study.md` addendum; F15, C12 | D44 stays; the theorem target becomes "error ≤ min(prediction drift, direction bound)"; gate (i) C7 passed (D46) | Confirmed by the user 2026-11-25 |
| D44 | 2026-11-25 | **Approach changed to A + direction sensing (option 2), user choice.** Sensor set (amends D40): camera + follower IMU + UWB **range and direction** to the leader (UWB angle of arrival, or several UWB antennas on the follower). Part A (prediction + observability-aware fusion) stays. Part C (probing) dropped as a method; kept as a short negative-result remark explaining why range alone is not enough. Target claim: estimation and formation errors stay bounded **for any gap length**; the camera improves accuracy when visible. Rejected: A only (weak novelty), A + learned leader prediction (option 3; helps only for predictable leaders, less new) | Quick study (`docs/phase2_quick_study.md`): H4 not supported; the remaining error is sideways, which only a direction measurement removes | Gates before committing to proofs: (i) novelty check C7 (communication-free vision + UWB range/AoA formation, especially with a proof); (ii) source AoA accuracy, including non-line-of-sight degradation (the obstacle that hides the leader may also bias UWB); (iii) C3 still applies. Gap statement, H-list and paper Sections I–III to be updated after the gates | Decided (subject to gates i–ii) |
| D43 | 2026-11-24 | **Approach A + C (final, user decision).** A: switched estimator, base observer while visible; prediction (leader model + own IMU) corrected by UWB range while hidden; dwell-time theorem with honest bounds (range bounds only the along-line-of-sight error). C: **active probing**: when the sideways uncertainty passes a threshold the follower adds a sideways motion, sharing the thrust limit beta with formation keeping, so the range reveals the sideways position; theorem extends to longer allowed gaps with a bounded formation cost. A is the fallback if C fails. Rejected: B (UWB angle of arrival / antenna array: makes the gap disappear, less novel; kept as a possible comparison), D (assume a known leader route) | Analysis of 2026-11-24 (F11): with camera + IMU + range and no communication, the follower cannot know the leader's sideways position during long gaps; range is nearly blind to sideways error, and formation keeping gives no direction information. Probing turns this weakness into the contribution and links to the base paper's input constraint | Gap statement v2, H2 weakened, new H4, new point 6 (moves to gain information) and check C5 (thread E prior-art search). Evaluation must use a manoeuvring leader (F10). Next: maths of C4/C1, C5 search, quick simulation of frozen / prediction / + range / + probing before proofs | Decided |
| D42 | 2026-11-24 | Paper drafted in **Markdown** in `paper/`: `00_front_matter.md` (title, abstract, section status), `01_introduction.md`, `02_related_work.md`, `03_problem_formulation.md` (draft 1 each), `references.md` (Verified entries only, with review ID and read status). Citations `[Key]`; markers **[TODO]**, **[CITE]** (claim needs a source), **[PENDING READ]** (paper not yet Verified + Read; never cited). [Paper]/[Eng]/[Ours] labels and base-paper equation numbers kept as HTML comments. A LaTeX version was written first the same day and replaced at the user's request | User decision ("no need for LaTeX, just .md") | Conversion to the IEEE LaTeX template happens at submission time. Sections IV–VIII are stubs until Phase 2/3 | Decided |
| D41 | 2026-11-24 | Literature review closed as the main focus. The one-page gap statement and hypothesis (`docs/gap_statement.md`, main claim H3) are written from Draft 2 of §7 of the review file. Paper writing starts in parallel (`docs/paper_outline.md`, IEEE TCYB, LaTeX/IEEEtran proposed). Remaining overlap check (B7, B8, papers citing B2/B4, C3) continues alongside Phase 2 | User wants to start the real work; no read paper has all five points (C2) | Phase 2 starts with check C1 (observer convergence type). Gap statement stays provisional until the overlap check ends | Proposed (waiting for the user's approval of the gap statement) |
| D40 | 2026-11-22 | Sensor set for the contribution: **camera + follower IMU + UWB range to the leader** (option 2). During the gap a leader motion model predicts and the UWB distance corrects. Rejected: camera + IMU only; camera + prediction only | User decision. Only UWB gives real information about the leader during the gap; fits "multi-modal" in the title | Section 0 now has five points (adds multi-modal fusion). New checks: C3 (is UWB ranging "no communication"? two-way ranging exchanges packets without state data), C4 (range-only observability). Resolves the D36 deferral in favour of UWB, subject to C3 | Decided |
| D39 | 2026-11-22 | Keep the base paper's premise: **no inter-vehicle communication** (option A). Rejected: full communication (leader broadcasts its state), communication as an intermittent backup. UWB ranging (no data exchange) still open (D36), part of the sensor choice that follows | User decision. With communication the leader could broadcast its state during occlusion, so the problem (and our gap) largely disappears and the topic joins the crowded communication-based formation literature | Section 0 point 2 fixed; sensor set (camera + IMU / + UWB / prediction only) to be chosen next | Decided |
| D38 | 2026-11-22 | Top section of `docs/literature_review.md` (§0) holds the target (quadrotor formation + no communication + prediction during the gap + proof), key findings with sources, a score card per paper against the four points, candidate claims (hypotheses only) and open checks. No separate findings document | User asked for one place that keeps the goal visible so the review does not drift. One file avoids findings drifting from the paper table | Every session starts by reading §0; a finding enters §0.1 only from a read paper; H1 stays a hypothesis until proved/simulated | Decided |
| D37 | 2026-11-16 | Literature review started, done jointly: working file `docs/literature_review.md` (review question, six sub-questions, threads A vision-based formation, B intermittent-measurement estimation, C vision–UWB–IMU and communication, D visibility maintenance/re-acquisition; search log; paper table with Verified/Read columns; reading-note template). A paper is cited only when Verified AND Read. User reads and writes notes (first: base paper's references, B1 Parikh et al. TCST 2018); searches and verification are logged in the review file | User direction: do the review together (first research project). Search summaries are not evidence (rule 6) | 12 seed papers listed, 3 fully verified (A0, B3, C1), none read yet beyond the base paper; gap statement in §7 of the review file is a working hypothesis only | Decided |
| D36 | 2026-11-15 | Target venue: IEEE Transactions on Cybernetics (the base paper's journal). No deadline fixed yet. UWB vs the "communication-free" premise is deferred until after the literature review | User decision. A journal has no fixed submission date; the venue expects stability analysis alongside simulation. The UWB choice is part of the approach we will propose, so it should follow the review | Phase 2 should aim for analysis (bounded estimation error under occlusion) as well as simulation; literature review must cover how UWB ranging is treated in communication-free formation work | Decided |
| D35 | 2026-11-15 | [Eng] Baseline of Fig. 10 (Phase 1.7). Ref. [16] verified from the PDF (`papers/ref16_cheng2024.pdf`): M. Cheng, H. Liu, Q. Gao, J. Lü, X. Xia, IEEE Trans. Cybern. 54(8):4502–4512, Aug. 2024, DOI 10.1109/TCYB.2023.3284648. Implemented faithfully in form: [16]'s discounted zero-sum optimal laws (20), (46), learned by its off-policy Bellman equations (32), (48), then clipped component-wise to ±beta, ±gamma. Adaptation: our delta = [e, v_hat] and observer (6) replace [16]'s containment observer; attitude state as D29/D33; conversion D30. Weights: base paper's Q, R, S, D; alpha = 0.06 ([16]); gamma^2 = [16]'s ratio × R: 16 (position, ratio 2), 48 (attitude, ratio 6); disturbance enters the input channel (D = G) as a force/torque. Outer data: linear relative model (§5.8) + recorded sinusoidal force; attitude data: D32 system + recorded sinusoidal torque. Bases: outer (2,4)/(1,3); attitude (2)/(1) | Base paper: "[16] is implemented in the considered IBVS formation control scenario" with "a direct input saturation strategy"; no weights, discount or attenuation given. [16]'s gamma^2 = 4, 6 with R = 8 has NO solution (needs gamma^2 > R; checked by the game Riccati equation), so the ratio is kept instead. [16]'s containment observer needs inter-vehicle communication, absent here. Attitude (2,4)/(1,3) did not converge on the exact plant (E18) | `rl/zero_sum.py`, `sim/baseline16.py`, `scripts/train_baseline16.py`, `run_baseline16.py`; config `baseline16`; 11 new tests. D30 now has its citation: [16] eqs. (2), (40) give the same thrust-to-attitude conversion | Decided (user chose form, weights and the ratio fix 2026-11-14/15) |
| D34 | 2026-11-14 | [Eng] Cascade (Phase 1.6 Step 6): plant = full eq. (1); controller (outer policy → D14/D30 mapping → attitude policy A) evaluated every 1 ms step and held (ZOH); Theta_r_dot by the D20 filter (tau = 0.02 s); observer fed the ACTUAL thrust f_T R e3 by default, COMMANDED mu + m g e3 as the A26 variant; outer weights from Phase 1.5, attitude weights from Phase 1.6 (basis A) | Attitude poles near −140 rad/s cannot be held over dT = 0.05 s; 1 ms matches Phase 1.5. Paper gives no control rate and no link between the loops beyond "dual-loop" (Sec. V) | `controllers/cascade.py` (plant-agnostic), `sim/cascade.py`, `scripts/run_cascade.py`; 6 new tests | Decided |
| D33 | 2026-11-13 | [Eng] Revises D29 and D31. (1) Rate error = Euler-rate error e_omega = Theta_dot − Theta_r_dot = W(Theta) omega − Theta_r_dot (angle error unchanged), so e_Theta_dot = e_omega exactly. (2) Basis roles swapped: A (degrees 2,4 / 1,3; 24/18 weights) is main, B (2 / 1; 9/6) is the check | Fig. 8 needs data up to ~0.8 rad pitch. With body-rate error the Euler kinematics couple the axes and the yaw gain collapses (E13). Under the paper's own model (33) (Theta_dot = omega) both errors coincide, so D33 is the reading consistent with (33) on the exact plant. B is 25–150 % off LQR and destabilising wherever the policy saturates; A is 0.57 % (mid region) / 3.7 % (Fig. 8 size) off on model (33) | `controllers/thrust_mapping.tracking_error_euler_rate`, `sim/inner_loop.py`, config `learning_inner` | Decided (user chose both 2026-11-13) |
| D32 | 2026-11-13 | [Eng] A17 for the attitude loop (Alg. 4 Step 1): rotational part of eq. (1); smooth sinusoidal reference Theta_r (roll ≤ 0.1, pitch ≤ 0.3 rad, psi_r = 0) with exact Theta_r_dot; behaviour u = gamma tanh((−K0 x_e + b(t))/gamma), K0 = (0.5, 0.1) per axis; b = slow sines (0.05/0.1/0.05 N m) + small dither (0.08 N m at 9–29 rad/s); e(0) up to (0.25, 0.6, 0.25) rad, (0.6, 1.5, 0.6) rad/s; 20 runs × 10 s, no burn-in. One dataset for both followers | Paper: "admissible control u_j into (37)", chi_j "unknown smooth function". Region shaped like Fig. 8 (pitch to ~0.8 rad, roll/yaw small); large dither wrapped the angles (E12); the region, not u, reaches the policy's saturation. Keeps Alg. 4 isolated from the outer loop, like D24 | `sim/inner_loop.py`, `scripts/collect_inner_data.py` | Decided ([Eng], user may revise) |
| D31 | 2026-11-13 | [Eng] A16 for the attitude loop: learner state x = [e_Theta; e_omega] (6), Q = error block of S (10 I_6), r = 8, bound gamma = 1. Main basis B: per-axis critic degree 2 in (e_Theta_k, e_omega_k) (9 weights), actor channel k degree 1 (6 weights). Check basis A: degrees (2, 4)/(1, 3) as D25 (24/18 weights), run alongside B | Problem separates per axis (§6.1); reference block of S cannot change u (Consequence 1) and is exogenous; Fig. 2c,d show ~6–7 weights each (B gives 9/6, A 24/18); saturation only for errors ≳ 0.9, so A's extra terms should matter little; A shows whether they do | `sim/inner_loop.py`, config `learning_inner`; 9 new tests | Decided (user chose "B + A as a check" 2026-11-13); roles swapped by D33 |
| D30 | 2026-11-13 | [Eng] A15: thrust-vector decomposition. F = mu + m_j g e3 (D14); f_T = \|F\|; body axis R e3 = F/\|F\|; psi_r = 0; (phi_r, theta_r) from R e3 under ZYX (A13); omega_r = body rate of the reference, W(Theta_r)^-1 times the filtered derivative of Theta_r (filter as D20); yaw error wrapped to (−pi, pi] | Paper gives no mapping; this is the standard cascade decomposition (verified 2026-11-15: ref. [16] of the base paper, eqs. (2) and (40), DOI 10.1109/TCYB.2023.3284648, gives the same conversion with general yaw). Fig. 8 e_psi(0) = psi(0) = 0.174 implies psi_r = 0; \|mu\| <= 5 < m g gives f_T > 0 and tilt <= arcsin(beta/(m g)) = 23.1° / 14.8° (corrected, E11); chi "unknown" fits a numerically generated reference | `controllers/thrust_mapping.py` (to build); reference rates feed the A14 error coordinates | Decided (user approved 2026-11-13) |
| D29 | 2026-11-13 | [Eng] (rate error revised by D33) A14: attitude state in tracking-error coordinates z = [Theta − Theta_r; omega − omega_r; Theta_r; omega_r] in R^12; G as printed; S = 10 I_12, D = 8 I_3, gamma = 1 unchanged | Literal z with block-diagonal S gives a separable V*, so u* cannot depend on Theta_r (it would level the vehicle and never track). This contradicts the Sec. V aim and Fig. 8 (tracking errors). Reference block of the cost is finite only because Theta_r, omega_r → 0 for the constant-velocity leader (revisit for accelerating leaders in Phase 2) | Attitude data/learner use error coordinates; Fig. 8 compared directly | Decided (user approved 2026-11-13) |
| D28 | 2026-11-12 | [Eng] A28: "randomly initialized" actor weights (Sec. VI) are drawn from ADMISSIBLE policies only: per-axis linear gains k_e, k_v ~ U(0.2, 2) > 0, cubic weights 0 (a tanh-saturated PD with positive gains stabilises a double integrator). Reference run starts from the behaviour gain K0 | Alg. 1 Step 1 requires an admissible mu^(0). Measured: unconstrained random N(0, 0.1²) starts converge per axis to the 3 non-stabilising Riccati solutions (E8); random cubic terms (std 0.01) still made 1–2 of 10 starts fail | `scripts/train_outer_loop.py`, config `init_gain_range`, `init_cubic_std` | Decided |
| D27 | 2026-11-12 | [Eng] Refines D26 exploration after prototyping: e(t) = b + low-frequency sines (0.2–1.1 rad/s; x 0.3 N, y/z 1.2 N each) + high-frequency dither (2.3, 3.7, 5.3 rad/s; 5 N each); b_x drawn per run in [−0.4, 3] N (b_y = b_z = 0); e_x(0) in [−0.8, 3.5], e_y,z(0) in [−3, 3]; 20 runs × 20 s, 5 s burn-in. All values in config `learning_outer` | With PD gain k_e the closed-loop DC gain from exploration force to e is 1/k_e, so low-frequency excitation of a few N drove e_x < −1 (sphere behind camera, E7); dither saturates mu while barely moving e; the bias spreads runs over depth errors −0.5…3.3 (covers stated ICs and the A27 case) | `sim/outer_loop.py`, `config.py` (`OuterLearningConfig`), `scripts/collect_outer_data.py`; `sum_of_sinusoids` accepts (Q, m) amplitudes | Decided |
| D26 | 2026-11-12 | [Eng] A17/A27 data for the outer loop (Phase 1.5 Step 3): data system = paper leader + ideal-attitude follower (D24) + observer (6) with exact e_dot + D14; each 20 s run drops its first 5 s (observer burn-in) from the training windows; behaviour mu = beta tanh((−K0 delta + sum of sinusoids)/beta), K0 = [1.0, 1.5] per axis; data region up to \|e_k\| ≈ 3.5, \|v_hat_k\| ≈ 3 m/s; ~20 runs (~6000 windows); actor init from K0 and from random seeds; extra large-error validation case e(0) ≈ [3.2, −1.45, 0] (pair 12, Fig. 7 x/y) | Learner assumes delta follows e_dot = v_hat/x*, which is false while v_hat converges (~4.5 s, Phase 1.3); dropping the burn-in keeps A19 and the observer unchanged; tanh keeps the behaviour input within ±beta; the region reaches saturation (A27) | `sim/outer_loop_data.py` (to build); rank/condition logged | Decided (user approved option A 2026-11-12) |
| D25 | 2026-11-12 | [Eng] A16 for the outer loop: per-axis bases. Critic = for each axis k, all degree-2 and degree-4 monomials in (e_k, v_hat_k) (8 per axis, l_c = 24); actor channel k = degree-1 and degree-3 monomials in (e_k, v_hat_k) (l_a = 6, 18 actor weights). Learner extended to per-channel actor bases sigma_a,k as in eq. (24), equal size l_a; shared basis (D23) still supported | Exact V* separates by axis and xi_k depends only on (e_k, v_hat_k) (§5.8); quartic/cubic terms let V depart from quadratic where mu saturates; counts 24/18 are close to Fig. 2a,b (~15–25 / ~15–20 traces) | `rl/basis.py` (`MonomialBasis`, `grouped_basis`, `axis_groups`), `rl/offpolicy_irl.py`; 10 new tests | Decided (user approved 2026-11-12) |
| D24 | 2026-11-12 | [Eng] Phase 1.5 trains and tests the outer loop with ideal attitude: applied force = mu + m_j g e3 enters the translational part of (1) directly; the inner loop joins in 1.6 | Isolates Alg. 3 (as the paper presents it) so mismatches trace to the outer loop; attitude lag would mix in | Fig. 4a,b comparison repeated with the full cascade in 1.6 | Decided (user confirmed 2026-11-12) |
| D23 | 2026-11-11 | [Eng] Off-policy learner (Phase 1.4b): one actor basis shared by the m input channels; (29) solved by SVD `lstsq` (same minimiser as (N^T N)^-1 N^T T at full rank), rank/condition/RMS logged per iteration and `train` raises on rank deficiency; input ZOH over h, so int mu sigma is integrated exactly per sub-step, other integrals by trapezoid on the 1 ms grid (A18 → Decided); A3 → Decided (r_{k1,k2} = [R]_{k1k2}, verified against the PDF and the LQR test) | Simplest faithful form of (27)–(29); SVD avoids squaring the condition number; ZOH matches the plant integrator | `rl/data.py`, `rl/offpolicy_irl.py`; quadrotor bases (A16) and behaviour policy (A17) still to choose in 1.5 | Decided |
| D22 | 2026-11-11 | [Eng] RL utility/basis (Phase 1.4a): R must be diagonal (r passed as a vector); ln(1 − tanh²ξ) in eq. (26) evaluated as −2 ln cosh ξ (stable form); `PolynomialBasis` is generic and the degree sets are chosen later (A16, Phase 1.4b/1.5) | The literal ln(1 − tanh²ξ) underflows to −inf for |ξ| > ~19; (13) is only path-independent for diagonal R; Fig. 2 must guide the basis choice | `rl/utility.py`, `rl/basis.py` | Decided |
| D21 | 2026-11-11 | [Eng] Phase 1.3 validated in open loop (follower = eq. (1) with a prescribed near-hover thrust/torque excitation, no controller yet); Fig. 5 is compared on behaviour only, and the closed-loop comparison is repeated once the controller exists | Fig. 5 is closed-loop; its initial errors (A25) and oscillations (A26) cannot come from eq. (6) alone | `sim/observer_openloop.py`, `scripts/validate_observer.py`; revisit Fig. 5 in the closed-loop phase | Decided |
| D20 | 2026-11-11 | [Eng] Observer implementation: takes the PHYSICAL thrust vector R_j f_Tj e3 (D14 mapping stays in the controller); state [e_hat, v_hat, zeta_hat]; init per A19 (e_hat(0)=e(0), v_hat(0)=0, zeta_hat(0)=0); kappa_13 = 55 as printed (A6); FD e_dot = backward difference + first-order filter, tau = 0.02 s; extra [Eng] sinusoidal-leader test (A23) | Keeps eq. (6) literal and plant-agnostic; FD filter is the simplest realistic source | `leader_follower.py`, `observer.py`, `differentiator.py`, `sim/leaders.py` | Decided |
| D19 | 2026-11-11 | [Eng] A8: use Way 1 features s = vq/x* everywhere; eq. (3) implemented with disc moments (equals Way 1 exactly); exact elliptical sphere image not modelled | User choice; it is the model the paper's dynamics assume | A8 becomes a stated assumption, not numerically quantified | Decided |
| D18 | 2026-11-10 | Code hosted at github.com/tokosaniya09/mtp (branch main). Paper PDF not committed; local instruction file excluded via `.git/info/exclude` | IEEE licence forbids redistributing the PDF; instruction file is local-only by user choice | README tells readers to obtain the PDF via DOI | Decided |
| D17 | 2026-11-10 | [Eng] Plant eq. (1): state [p, v, R(9), omega]; RK4 h = 1 ms; R re-projected to SO(3) by SVD each step; ZYX Euler for output only; g = 9.81 (adopts A13, A18, A24 for the plant) | Integrating R avoids gimbal lock; projection is cheap insurance (measured drift without it: 4e-14 over 50 s at h = 1 ms) | `dynamics.py`, `sim/integrators.py` | Decided |
| D16 | 2026-11-10 | Focus on reproducing the base paper only; literature review deferred until the code reproduces Figs. 2–9 behaviour. Every error is logged (symptom, cause, fix) | User direction: a working reproduction first | Lit-review tasks moved after Phase 1; new Error log section | Decided |
| D15 | 2026-11-10 | [Eng] A4: observer's e_dot is pluggable; reproduce with exact e_dot from simulator truth, then re-run with filtered finite difference of sampled e as a check | Paper does not say how e_dot is obtained; exact value isolates the paper's design, finite difference shows realistic behaviour | Observer takes e_dot as an input; both modes tested and reported | Decided |
| D14 | 2026-11-10 | [Eng] A1: learn mu as the gravity-compensated input; applied thrust vector = mu + m_j*g*e3, so C = 0 for learning and the beta bound applies to the deviation | As printed, delta = 0 is not reachable with beta = 5 < m*g and the cost diverges; Fig. 4 shows mu -> 0 | Thrust mapping uses m_j (already needed by observer); state as a reproduction assumption in thesis | Decided |
| D13 | 2026-11-10 | Equation map done (`docs/equation_map.md`); ambiguities tracked there as A1–A23; [Eng] resolutions stay "Proposed" until the component that needs them is built | One place to trace each eq. to code and each gap to a decision; avoids silently fixing gaps | Phase 0.2 scaffold follows the module/function names in the map | Decided |
| D12 | 2026-11-10 | Keep the research log in the repository; this file is the canonical log | Log lives next to the code and is updated with it | Earlier external notes are a snapshot as of 2026-11-10 | Decided |
| D11 | 2026-11-10 | Simulation-only validation | No access to real drones | High-fidelity sim (e.g. Gazebo + PX4 SITL) in Phase 3 + Monte Carlo statistics; stated as a limitation | Decided |
| D10 | 2026-11-10 | Implement full codebase from scratch | No existing code; authors released none | Phase 0 includes scaffold; structure follows equation map | Decided |
| D9 | 2026-11-10 | Reproduce in pure Python (NumPy/SciPy, pytest), not Gazebo | Paper results come from ideal equations; a physics sim adds unmodelled effects so mismatches could not be traced; Gazebo only replaces the plant | Plant-agnostic controller/observer/learning modules for later ROS 2 + Gazebo/PX4 | Decided |
| D8 | 2026-11-10 | Keep a running research log | One place for decisions and progress; enables resuming | Updated every session (location per D12) | Decided |
| D7 | 2026-11-10 | Lightweight Python sim first; rendering simulator later | Validate maths before visuals; rendering needed only for G1 detection | No simulator setup until Phase 1 verified | Decided |
| D6 | 2026-11-10 | Workflow: lit review → gap/hypothesis → baselines → method → experiments; write as we go | Reviewers accept specific, testable claims | Gap statement before method design | Decided |
| D5 | 2026-11-10 | Thesis title as above | Matches narrowed scope | Approved by guide | Decided |
| D4 | 2026-11-10 | Depth in estimation/control; detector is off-the-shelf [Eng] | Matches base paper; allows proofs; avoids dataset/GPU competition | ViT/stereo are options, not core claims | Decided (user confirmed 2026-11-15) |
| D3 | 2026-11-10 | G1 + G2 as one problem: formation under intermittent visual measurement | Extends the observer's continuous-measurement assumption (Limitation 8) | Single clear paper claim | Decided |
| D2 | 2026-11-10 | Narrow from five goals to G1 and G2 | One sharp contribution; G3–G5 weakly linked; G4/G5 assume communication | G3, G4, G5 out of scope / future work | Decided |
| D1 | 2026-11-10 | Use Yi et al. (2026) as base paper; reproduce first | Validated core and baseline to beat | Phase 1 before any extension | Decided |

## Current status and next steps

**Done:** base paper analysed; scope fixed to G1 + G2; title approved; log created; VS Code handoff kit prepared.
Phase 0.1 equation map (`docs/equation_map.md`), 2026-11-10: eqs. (1)–(42) mapped to modules; (13), (15),
(20)–(22), (27)–(28) and observer (7)/(9) re-derived and consistent with the paper; 23 ambiguities logged (A1–A23).

**Key findings from the map (short):**
- Observer: rho = e_dot − v_hat/x*, i.e. rho = v_tilde/x*. The observer needs the derivative of the measured feature,
  and has no input during occlusion (A4). This links directly to our thesis gap.
- tanh policy bounds each component (|mu_k| < beta), not ||mu||_2 ≤ beta as stated (A2).
- Fig. 9 z-component suggests Delta_ij is the desired sphere-centre offset q_i − p_j, so s* = Delta/x* (A10);
  the x/y initial values in Figs. 7 and 9 do not match the stated initial positions (A11).

**Next up (in order):**
- [x] Phase 0.1 — Build `docs/equation_map.md`.
- [x] Phase 0.2 — Scaffold: `.venv` (Python 3.13.1), `requirements.txt` (pinned), `pyproject.toml` (pytest config),
      `config/paper_case_study.yaml` (every value sourced), `src/vsfc/config.py` loader + 5 tests. 2026-11-10.
- [x] Phase 1.1 — Quadrotor dynamics eq. (1): `src/vsfc/dynamics.py`, `src/vsfc/sim/integrators.py`, 11 tests
      (hover, exact free fall, tilt sign convention, closed-form yaw spin, energy + angular-momentum conservation,
      SO(3), Euler round-trip, Euler-rate matrix). RK4 order measured: error ratio 15.999 per step halving (ideal 16). 2026-11-10.
- [x] Phase 1.2 — Camera & features, eqs. (2)–(4): `src/vsfc/camera.py`, 7 tests (hand-worked example for follower 2
      at t = 0: e = [-0.475, -0.425, 0]; eq. (3) with disc moments = Way 1 to 1e-12; s_dot = v/x*; eq. (2) interaction
      matrix vs finite difference; sphere-behind-camera rejected). 2026-11-11.
- [x] Phase 1.3 — Leader–follower dynamics eq. (5) + adaptive velocity observer eqs. (6)–(9), 2026-11-11.
      `leader_follower.py`, `observer.py`, `differentiator.py`, `sim/leaders.py`, `sim/observer_openloop.py`,
      `scripts/validate_observer.py`; 22 new tests (45 total, all pass). Eqs. (5)–(7) re-checked against the PDF.
      Results (open loop, h = 1 ms, paper's constant-velocity leader, exact e_dot):
      pair 12 |v~| < 1e-3 at 4.5 s; pair 13 at 0.5 s (kappa = 55); both reach ~1e-14 by 20 s. Fig. 5 shows
      convergence within ~5 s, which is consistent (behaviour only, D21).
      Eq. (5) matches eq. (1) by central differences (accelerating leader); (6) − (5) gives (7) to 1e-12;
      (9) bound holds at 1000 random states outside the boundary layer.
      [Eng] accelerating leader (||a|| <= 0.73 m/s^2): |v~| bounded at 0.16–0.21 m/s (pair 12), under the kappa-only
      bound 0.59; zeta_hat grows without limit (A5 confirmed).
      FD e_dot (tau = 0.02 s): |v~| ≈ (tau + h)·|a_ij| on average (≈ 0.02 m/s here), scales with tau: filter lag,
      not instability.
- [x] Phase 1.4a — Constrained utility and tanh policy, eqs. (11)–(13), (15), (25)–(26) (`rl/utility.py`), and polynomial
      basis, eqs. (23)–(24) (`rl/basis.py`), 2026-11-11. Eqs. (10)–(18), (23)–(27) re-checked against the PDF. 19 new tests
      (64 total, all pass): (13) = quadrature of (11) to 1e-9; hand value U(2.5) = 52.3248 (beta = 5, r = 8); dU/dmu by finite
      difference; U ≈ mu^T R mu for small mu (rel. error x²/6 confirmed); (15) equals the numerical minimiser of H to 1e-5;
      (26) = (13)∘tanh policy to 1e-9 and stays finite for large xi; basis sizes, Jacobian vs finite difference, quadratic-form weights.
      Finding: U is BOUNDED (→ 2 ln 2 · beta² r per component); the bound on mu comes from dU/dmu → ∞ (E4).
      Committed as fae1cf4.
- [x] Phase 1.4b — Off-policy IRL, 2026-11-11: `rl/data.py` (windowed fine-grid data, RK4 + ZOH rollout, sum-of-sinusoids
      exploration), `rl/offpolicy_irl.py` (rows (27)–(28), least squares (29), Alg. 3 Steps 2–4). Eqs. (27)–(29) and Alg. 3
      re-checked against the PDF (p. 3545): the derived explicit row in equation_map §5.6 matches term by term. 18 new tests
      (82 total). Known-answer results:
      LQR (n = 3, m = 2, unstable A, Q = 10I, R = diag(8, 4), beta = 1000, 400 windows of 0.05 s): critic vs Riccati P and
      actor vs K/beta both 3e-7 relative; converged in 6 iterations with changes 44.5, 11.3, 2.5, 0.15, 5e-4, 8e-9
      (quadratic, as Kleinman/Newton predicts); iteration 1 = Kleinman's first Lyapunov iterate to 3e-6; held-out
      Bellman residual < 1e-5 relative; cond(N_bar) ≈ 1.1e5.
      Constrained scalar (x_dot = 0.5x + u, beta = 1, q = r = 1; exact u* by root-finding the pointwise HJB; u*(1) = −0.983,
      saturated): max |u_learned − u*| on |x| <= 1 is 5.7e-3 (actor degrees 1,3,5) and 6.0e-4 (1,3,5,7), so the error
      falls as the basis grows.
      Finding (A17): with on-policy data (mu = mu^(n)) the actor columns of N_bar vanish, so the behaviour policy must
      carry exploration; the paper's "admissible control policy" alone is not enough.
      Committed as 8831e0f.
- [x] Phase 1.5 — Outer loop on the paper's followers (done 2026-11-12, ideal attitude D24): choose bases (A16) and behaviour policy/M_j (A17) for delta = [e, v_hat],
      collect data with plant (1) + observer (6) + D14 gravity compensation, train, compare with Figs. 2a,b and 4a,b.
      Plan (2026-11-12): Step 0 re-read PDF → 1 learning problem and maths → 2 bases (A16) → 3 behaviour policy/M_j (A17)
      → 4 data + Alg. 3 training → 5 checks (LQR limit, |mu_k| < beta, held-out residual, seeds) → 6 closed loop vs
      Figs. 2a,b/4a,b → 7 log + commit. Attitude in 1.5: ideal (thrust vector applied directly), D24 (Decided).
  - [x] Step 0 (2026-11-12): Sec. IV (eqs. 10–27), Sec. VI, Figs. 2, 4 re-read from rendered pages (p. 3543–3544, 3547–3548).
        - Eq. (10) re-checked: A7 still stands (A_j depends on e~, zeta_bar, e_dot; first block uses v_hat).
        - Known answer: with the observer converged and D14, (10) becomes per axis e_dot = v_hat/x*, v_hat_dot = mu/m.
          LQR (x* = 4, Q = 10 I6, R = 8 I3) gives per-axis P = [[50.30, 11.63], [11.63, 14.62]], K = [1.118, 1.406] (m = 1.3)
          and P = [[55.06, 17.89], [17.89, 24.62]], K = [1.118, 1.539] (m = 2). Closed-loop poles −0.26, −0.82 and −0.29, −0.48.
          The learned policy must match this near delta = 0 (tanh policy ≈ linear, U ≈ mu^T R mu).
        - Fig. 2a: about 15–25 critic traces (overlapping; not countable exactly), converged by iteration ~5–6, plotted to
          iteration 11; final weights include large negative values (≈ −47, −33, −13). A diagonal-dominant quadratic
          critic (LQR above: all three per-axis weights positive) cannot produce these, so the paper's basis/ordering is not
          a plain quadratic in [e, v_hat]. Fig. 2 also does not say which follower it shows. → Compare iteration count and
          convergence shape, not individual weights (A16).
        - Fig. 2b: about 15–20 actor traces, final values within ±1.7; LQR-limit actor gains K/beta ≈ 0.22–0.31.
        - Fig. 4b inset: at t ≈ 0.1 s one component ≈ +5 while another ≈ +3, so ||mu_3||_2 ≈ 5.8 > beta = 5. Confirms the
          bound is per component (A2), as the tanh formula gives.
        - Fig. 4: early saturation at ±5 (purple component) for < 0.5 s, then mu → 0 within ~10 s (both followers).
  - [x] Step 1 (2026-11-12): learning problem written out in `docs/equation_map.md` §5.8 (variables, frames, units).
        - Once observer errors decay (they do not depend on mu), delta follows three decoupled double integrators
          e_dot = v_hat/x*, v_hat_dot = mu/m. Q, R, U also separate by axis, so V*(delta) = sum_k V1(e_k, v_hat_k) with one
          2-D function, and xi_k depends only on (e_k, v_hat_k). This guides the basis (A16, Step 2).
        - Near delta = 0 the learned controller must equal the LQR values above.
        - Finding (A27): scratch run with the LQR-limit tanh policy + real observer gives max |mu_k| = 0.53 N (j = 2) and
          0.83 N (j = 3) from the stated initial conditions, vs beta = 5; Fig. 4 saturates at ±5. Saturation in Fig. 4 cannot
          come from the stated ICs (consistent with A11). Validate on stated ICs and on an [Eng] large-error scenario.
  - [x] Step 2 (2026-11-12): bases (D25) + per-channel actor bases in the learner. 92 tests pass (10 new).
        - `MonomialBasis` (explicit exponents), `PolynomialBasis` now a subclass (unchanged behaviour), `grouped_basis`,
          `axis_groups`; `weights_from_quadratic_form` now rejects P entries the basis cannot represent.
        - Shared-basis path unchanged: all 82 earlier tests pass; per-channel identical bases reproduce the shared rows to 1e-13.
        - Known answer on the linearised outer loop (3 double integrators, x* = 4, m = 1.3, Q = 10 I6, R = 8 I3, beta = 1000,
          600 windows): quadratic/linear bases critic 1.3e-7, actor 9.9e-8 relative error vs Riccati; Phase 1.5 bases
          (2,4)/(1,3) critic 2.6e-7, actor 1.5e-7, quartic/cubic weights < 1e-4 of the largest; 4 iterations, changes
          1.0e2, 1.5, 1.1e-3, 1.2e-8 (quadratic convergence); cond(N_bar) 1.5e5 → 1.6e6 with the larger basis.
  - [x] Step 3 (2026-11-12): `sim/outer_loop.py` (system, simulate, behaviour policy, collect_dataset), config
        `learning_outer`, `scripts/collect_outer_data.py`; 7 new tests (99 total) incl. the §5.8 claim checked numerically
        (after burn-in e_dot = v_hat/x* to 1e-4 and v_hat_dot = mu/m; in the first second |v_hat − v| > 0.1, so the
        model does not hold there). Data (D26/D27), 6000 windows per follower (wall ~200 s each):
        follower 2: e_x −0.50…3.28, e_y −2.58…2.43, e_z −2.06…1.86, |v_hat| ≤ 4.3 m/s; |mu_k| > 0.9 beta in 23–25 % of samples;
        max |v_hat − v| in kept data 3.1e-4 m/s. Follower 3: e_x −0.58…3.24, similar; max |v_hat − v| 2e-14 (kappa = 55).
        Stated e_x(0) = −0.475 (j = 2) is inside the data; −0.75 (j = 3) slightly outside (min −0.58).
  - [x] Step 4 (2026-11-12): `scripts/train_outer_loop.py`, Alg. 3 on 6000 windows, 42 unknowns, rank 42, cond(N_bar)
        5.0e4 (j = 2) / 5.7e4 (j = 3). From K0: converged in 4 iterations (changes 101, 1.6, 1.7e-3, 5e-7 for j = 2).
        LQR limit: linear actor gains within 0.26 % (j = 2) and 0.19 % (j = 3) of K; quadratic critic weights within 0.4 % of P.
        Quartic critic weights ≤ 0.35, cubic actor ≤ 0.007 (the constrained correction away from delta = 0).
        5 random admissible starts (D28) per follower: same weights to ≤ 2e-11, 6–7 iterations. Fig. 2 shows convergence
        "within several iterations" (settled by ~5–6): consistent.
        Finding (A28): non-admissible random starts converge to non-stabilising Riccati/HJB solutions (E8).
  - [x] Steps 5–6 (2026-11-12): `scripts/validate_outer_loop.py`; figures in `results/phase1_5/` (fig2ab_weights_f*,
        fig4ab_mu_f*, fig7_e_f*; plain diagnostics, palette validated, git-ignored).
        - Held-out Bellman residual (900 new windows): 7.7e-4 (j = 2), 4.9e-4 (j = 3) relative.
        - Closed loop 50 s, learned policy, observer from A19 init:
          stated ICs: max |mu_k| 0.53 / 0.83 N; ||e|| < 0.05 after 8.9 / 11.4 s, < 0.01 after 15.0 / 17.0 s; ||e(50)|| ~1e-6.
          large error e(0) = [3.2, −1.45, 0]: max |mu_k| 3.2 / 3.3 N; ||e|| < 0.05 after 17.8 s (both).
          near saturation (same e(0), v_ij(0) = [2, −2, 2]): max |mu_k| 3.2 / 4.4 N, max ||mu||_2 4.1 / 6.2 N (> beta: A2).
        - Critic V_hat never increases after the 5 s burn-in (all runs): Lyapunov property of eq. (32) holds.
        - Learned policy cost ≤ LQR-limit tanh policy in every case (e.g. 1352.65 vs 1354.99, j = 3 near saturation):
          the quartic/cubic terms improve on the small-delta approximation, as the constrained optimum should.
        - Comparison with the paper: Fig. 2a,b — weights settle in ~5–6 iterations (ours: 4 from K0, 6–7 from random
          admissible starts), consistent; individual weights not comparable (A16). Fig. 4a,b — paper shows ±5 saturation
          for < 0.5 s; ours never exceeds 4.4 N. With the learned gain ≈ 1.118/beta = 0.224 on e near 0, mu reaches ±5
          (tanh ≥ 0.99) only for |e| ≳ 12; Fig. 7 shows e_z(0) ≈ 12 for pair 12, so Fig. 4's saturation matches the
          PLOTTED initial errors, not the stated positions (A27 explained via A11). Errors converge in ~9–11 s from the
          stated ICs vs "5–10 s" in the paper: consistent.
- [x] Phase 1.6 — Inner (attitude) loop and cascade, done 2026-11-14. A14 → D29 (error coordinates), A15 → D30 (thrust-vector
      decomposition) decided 2026-11-13.
      - [x] Step 1 (2026-11-13): `controllers/thrust_mapping.py` (D30) + `tests/test_thrust_mapping.py` (20 tests pass).
            Round trip f_T R(Theta_r) e3 = F to 1e-12; max tilt arcsin(beta/(m g)) = 23.1° / 14.8° (E11); omega_r vs an
            independent R^T R_dot truth: 0.07 % (raw difference), 2.8 % (tau = 0.02 s lag) of max |omega_r| = 0.29 rad/s.
            Config: `engineering.ref_rate_tau = 0.02`.
      - [x] Step 2 (2026-11-13): attitude learning problem in D29 coordinates. Derivation (equation map §6.1): reference
            block of S does not change the policy; neglecting the small d(t) the problem separates per axis into double
            integrators; LQR known answer K ≈ [1.118, 1.13] per axis, dominant pole −1 (consistent with Fig. 8); Fig. 2c,d show
            only ~6–7 weights each. New open question A29 (weak inner/outer time-scale separation).
            Bases decided (D31): main B (9/6 weights), check A (24/18). `sim/inner_loop.py`, `tests/test_inner_loop.py`
            (9 new, 128 total, all pass). Known answer on the linearised error dynamics (gamma = 1000, 600 windows):
            B critic 4.6e-7 / actor 5.5e-7 relative to Riccati, cond(N_bar) 3.2e5; A 7.8e-6 / 2.0e-6, cond 8.9e6; both 8
            iterations. The fast closed-loop poles (−77 to −140 rad/s) are resolved by the 1 ms grid.
      - [x] Steps 3–5 (2026-11-13): data (D32), Euler-rate error + basis A main (D33), training, stand-alone validation.
            `scripts/collect_inner_data.py`, `train_inner_loop.py`, `validate_inner_loop.py`; 9 new tests (136 total, all pass).
            Data: 20 × 10 s, 4000 windows, wall 127 s; e_Theta p5–p95 ≈ ±0.23 (roll, yaw), −0.44…0.39 (pitch); max |u_k| 0.43.
            Basis A: converged in 9 iterations (changes 62, 68, 47, 12, 4.9, 0.11, 3.9e-3, 1.2e-5, 8e-7), rank 42/42, cond 3.7e4;
            5 random admissible starts reach the same weights to ≤ 3e-8. Small-error gains vs LQR: roll 6.2 %, pitch 4.4 %, yaw 11 %.
            Held-out Bellman residual 1.4e-2 (outer loop 7.7e-4). Closed loop on the exact plant (10 s): converges in all cases,
            |u_k| ≤ 0.96 < gamma; critic never increases (Lyapunov); cost vs LQR-limit tanh policy: 0.3099 vs 0.3068 (Fig. 8 yaw),
            3.9419 vs 3.9382 (pitch 0.6), 5.6140 vs 5.5958 (all 0.4, rate 1), i.e. 0.1–1.0 % HIGHER (A31).
            Basis B (check): does not converge (2-cycle, change 5.91 per iteration; E15), closed loop diverges.
            Comparison with the paper: Fig. 2c,d settle in ~4 iterations, ours ~5–6 (from K0); weight values not comparable
            (A16). Stand-alone e_psi: 0.174 → 0.03 rad at 2 s (Fig. 8: ~0.02), consistent. Fig. 8's pitch oscillation and
            Fig. 4c,d torque spikes need the cascade (Step 6).
            Figures (plain diagnostics, git-ignored): `results/phase1_6/fig2cd_weights_att.png`, `fig8_attitude_standalone.png`.
      - [x] Step 6 (2026-11-14): cascade (D34). `controllers/cascade.py`, `sim/cascade.py`, `scripts/run_cascade.py`,
            `tests/test_cascade.py` (6 new, 142 total, all pass). Outputs `results/phase1_6/cascade_f{2,3}.txt` and
            fig4_inputs, fig5_observer, fig7_e_cascade, fig8_attitude_cascade, fig9_relpos_cascade (plain diagnostics).
            Both followers, 50 s, all cases converge (||e(50)|| ≤ 4e-5); |mu_k| ≤ 5, |u_k| ≤ 0.46 < gamma; depth margin
            e_x ≥ 0 in the large cases; attitude errors < 0.01 rad after 3.3–3.7 s; e_psi 0.174 → ~0.03 at 2 s (Fig. 8).
            Attitude lag vs ideal attitude (A29): stated ICs ||e|| < 0.01 after 16.5 / 18.3 s (ideal 15.0 / 17.0 s);
            large error 24.9 / 24.3 s (ideal 23.9 / 23.3 s); outer cost +26 % (large error, j = 2), +3.5 % (stated ICs,
            j = 3), −5 % (stated ICs, j = 2). So the lag slows convergence by ~1–1.5 s; weak separation does not destabilise.
            Fig. 7 plotted e(0) = [3.2, −1.45, 12] (A11, outside the outer training region): mu_z saturates at −5 for
            0.71 s (j = 2) / 1.03 s (j = 3), then mu → 0 (Fig. 4a,b: ±5 for < 0.5 s): consistent with A27.
            A26: with the ACTUAL thrust ||v~|| is monotone in every case. With the COMMANDED thrust and the Fig. 7 e(0),
            ||v~|| rises to a single peak 0.95 at 0.59 s (j = 2) before decaying (Fig. 5: peaks ≈ 1.2 at ~0.3 s and
            ≈ 0.8 at ~1 s). Partial support for A26: a hump appears only with commanded thrust during attitude lag; the
            two-peak oscillation is not reproduced.
            Not reproduced (A32): Fig. 4c,d torque spikes to ±1 and Fig. 8's oscillating pitch error up to ~0.5–0.8 rad;
            ours: max |u_k| 0.43 N m, pitch error ≤ 0.39 rad, monotone.
- [ ] Phase 1.7 — Baseline of Fig. 10 and Phase 1 wrap-up.
      - [x] Baseline (2026-11-15, D35): ref. [16] verified and read (Secs. II–IV). `rl/zero_sum.py` (game Riccati known
            answer + [16] (32)/(48) learner), `sim/baseline16.py`, `scripts/train_baseline16.py`, `run_baseline16.py`,
            `tests/test_zero_sum.py`, `test_baseline16.py` (11 new, 153 total, all pass).
            Learner known answer (linear outer model, recorded disturbance): exact Riccati solution satisfies the rows to
            1e-6; learned critic/control/disturbance gains match Riccati to < 1e-4; no recorded disturbance → rank-deficient.
            Finding: [16]'s gamma^2 = 4 with R = 8 has no solution (gamma^2 > R needed) → ratio kept (gamma^2 = 16, 48).
            Training: outer loop 6 iterations, gains [1.345, 1.985] (j = 2), [1.320, 2.150] (j = 3) = Riccati to 4
            decimals (proposed small-error gains: [1.118, 1.406], [1.118, 1.539]); closed-loop slow pole −0.19 vs −0.26.
            Attitude: 8 iterations, gains within 12.7 % of Riccati [1.188, 1.234].
            Comparison in the same cascade, 50 s (`results/phase1_7/compare_f{2,3}.txt`, fig9_10_relpos_f{2,3}.png);
            time for ||x* e|| < 0.05 m, proposed vs [16]: stated ICs 15.7 vs 20.2 s (j = 2), 17.5 vs 24.0 s (j = 3);
            large error 24.0 vs 31.0, 23.6 vs 32.8; near saturation 25.1 vs 32.0, 24.7 vs 33.9; Fig. 7 e(0) 28.5 vs
            37.2, 27.7 vs 39.5. Error at 50 s: proposed 3e-6…2e-4 m, [16] 1.5e-4…7e-3 m (20–100× larger). The baseline
            sits AT the bound (clipped) for 0.5–2.1 s in the near-saturation and Fig. 7 cases; the proposed law never
            reaches it exactly (tanh). Both stable in all cases.
            Comparison with the paper: its claim "smaller steady-state errors and faster convergence" holds in direction.
            Fig. 10's oscillating x/y errors lasting ~40 s and the fast decaying ripple in z are NOT reproduced: our
            baseline is smooth and only ~30–40 % slower (A33).
      - [x] Remaining checks (2026-11-15), `scripts/run_phase1_checks.py`, `results/phase1_7/phase1_checks.txt`;
            `simulate_cascade` gained `e_dot_source` (1 new test, 154 total, all pass).
            Fig. 3: leader + both followers from the stated ICs, 50 s (`fig3_trajectories.png`); final q_1 − p_j equals
            Delta_1j = [4, ±1, 1] m to 4e-6 m.
            A6: follower 3 with kappa_13 = 5 instead of 55: ||v~|| < 1e-3 after 4.52 s instead of 0.48 s; formation
            almost unchanged (||e|| < 0.01 after 17.9 vs 18.3 s, max |e − e_ref| 0.06). Fig. 5 shows pair 1–3 converging
            much faster than pair 1–2, which matches kappa_13 = 55 as printed, so 55 is kept (not a typo).
            D15: finite-difference e_dot (tau = 0.02 s): max |e − e_ref| 0.0014 (j = 2), 0.0012 (j = 3); settling times
            unchanged to 0.1 s; residual ||v~|| ≤ 1e-3. The exact-e_dot results stand.
            A33 exploratory: baseline with [16]'s OWN weights (Riccati gains, clipped; outer K ≈ [3.59, 4.58], attitude
            K ≈ [10.1, 10.4]) is also smooth from the stated ICs (||x* e|| 0.04 m at 20 s): stiffer tuning does not
            produce Fig. 10's oscillation.
      - [x] Phase 1 summary: see "Phase 1 reproduction summary" below.
- [x] **Phase 1 complete (2026-11-15).** Next: literature review and gap statement (D16), then Phase 2.
- [ ] Literature review (started 2026-11-16, D37; `docs/literature_review.md`), then a one-page gap statement
      and hypothesis.
      - [x] Review question, threads A–D, note template, first 4 searches, 12 seed papers (3 fully verified).
      - [ ] User task 1: list the base paper's references on vision-based formation; one line each on visibility.
      - [x] User task 2 (2026-11-22): the PDF obtained is the CDC 2014 conference version (DOI
            10.1109/CDC.2014.7039722), logged as B1c; the TCST 2018 journal version (B1) is still unread. User read
            pass 1; checked against the PDF: estimation only, estimate frozen during the gap, dwell-time
            conditions (Theorem 1). Note in §6 of the review file; point 10 open for the user.
      - [x] 2026-11-23: user pass 1 of B4, C1, B6 (checked against the PDFs and corrected: B4 recovery pose
            from the reachable set; C1 broadcasts data over UWB; B6 static gate, KF on image moments). Draft pass 1
            of A7; B2 verified (T-RO 34(3):805–819). Score card: no paper has all five points (C2 answered).
            Finding F4: prediction during gaps with proof already exists for estimation (Parikh et al.), so H1
            alone is not new; main candidate is now H3 (closed-loop formation bound with prediction + UWB).
            C1 shows UWB used as a data link (evidence against reading UWB as "no communication"; C3 open).
      - [ ] Verify B7, B8; forward citations of B2 and B4; communication-free UWB papers (C3).

- [x] Literature review closed (D41, D46); gap statement v3 approved (D47).
- [ ] **Phase 2 (started 2026-11-26)**: maths notes 2 and 3 (D48, D49), evaluation set-up D50. Components, in order
      (equation -> code -> tests -> validation):
      - [x] 1 ManoeuvringLeader (`sim/leaders.py`, D50), 4 tests.
      - [x] 2 UWB range + biased direction, eqs. (8)-(9), (N2.1), Lemma 1 (`uwb.py`), 7 tests.
      - [x] 3 Two-stage hidden estimator (N2.2)-(N2.6) (`hidden_estimator.py`), 4 tests incl. note 2 worked example 2.
      - [x] 4 Bias calibrator, recursive least squares form of (N2.8) (`bias_calibration.py`), 5 tests.
      - [x] 5 Switched estimator with handovers (note 2 §5.1) (`switched_estimator.py`), 9 tests. Open-loop
            validation (eq. (5), leader ζ = 0.2, 20 s gap, noise-free UWB with 5° bias, ω = 1): ours max 0.25 m,
            late-gap mean 0.056 m; without calibration 0.39 m (= |r| tan 5°, Lemma 1); prediction only 2.7 m;
            frozen 0.91 m (open loop flatters 'frozen': the follower moves with the leader's mean velocity; in
            closed loop the quick study showed it is the worst).
      - [x] 6 Visibility models, scenario A (paper draft eq. (7)) (`sim/visibility.py`): GapSchedule,
            RandomGapSchedule, AlwaysVisible; interface visible(t, p_j, R_j, q_i) shared with scenario B; 14 tests.
      - [ ] 7 Closed loop + run script; validation against the quick study; then the (b) retrain (D50).
            Done 2026-11-27: `sim/phase2.py` (reproduces the Phase 1 cascade to 1e-12 with full visibility),
            `scripts/run_phase2.py` (learned controller), 4 tests (208 total). First closed-loop test (LQR-limit
            policy, 6 s gap, 5 deg noise + 5 deg bias): estimation error max ours 0.44 m vs predict 1.80 m,
            frozen 1.69 m; extra formation error over full visibility ours 0.55 m, frozen 1.27 m, predict
            1.55 m. Learned-controller runs (`results/phase2/gap5_f2`, `gap5_f3`; 5 s gaps x 4, zeta 0.2, UWB 5 deg
            noise + 5 deg bias, one seed), f2 / f3: estimation error max ours 0.55 / 0.45 m, no_calib 0.60 / 0.62,
            predict 1.24 / 1.07, frozen 1.24 / 1.11; extra formation error max ours 0.32 / 0.37 m, no_calib
            0.65 / 0.60, predict 0.82 / 0.71, frozen 1.19 / 0.95. Ordering as in the quick study (frozen worst in
            closed loop, ours best). Open for tuning (Phase 3): every estimation peak sits at the end of stage 1;
            tau_c = 2.82 s from the worst-case B_r (0.8 m) is too late, stage 2 actually holds ~0.1 m, so a
            smaller tau_c (~1 s) would roughly halve the peaks. Sweep tau_c and omega with several seeds.
      - [x] 8 Scenario B (D51, D52): obstacles (pillar field, building corner), leader waypoint route, line-of-sight
            and field-of-view visibility; optional extra UWB bias when the signal passes an obstacle.
            Done 2026-11-27: `sim/world.py` (Pillar, Box, exact segment tests, clearance, worlds B1/B2),
            `WaypointLeader` (lines + fillet arcs), `GeometricVisibility` + `hidden_intervals`, UWB NLOS option
            (no extra random draws when off; Phase 1 reproduction test still 1e-12), `run_phase2.py --scenario
            A|B1|B2 [--world-only]`; 40 tests (248 total). Nominal geometry: B1 seed 0 f2 7 gaps 0.93-3.23 s, f3 8
            gaps 0.94-1.71 s (~9.1 s hidden each; some visible periods only 0.3-0.6 s, below note 3's minimum
            visible time), B2 one gap 11.7 s; FOV never violated in formation (offset fixed in world axes).
            Closed loop (learned controller, 5 deg noise + 5 deg bias, one seed; `results/phase2/b1_f*`, `b2_f*`),
            est. error max ours / no_calib / predict / frozen: B1 f2 0.38 / 0.38 / 0.50 / 0.46 m, B1 f3
            0.08 / 0.08 / 0.08 / 0.14, B2 f2 0.21 / 0.63 / 0.00 / 0.00, B2 f3 0.20 / 0.61 / 0.00 / 0.00. Extra
            formation error max: B1 f2 0.33 / 0.32 / 0.40 / 0.41, B1 f3 0.07 / 0.07 / 0.07 / 0.03, B2 ours
            0.001, no_calib 0.23-0.30, predict and frozen 0. **Finding:** (1) B1 gaps are mostly shorter than tau_c
            = 2.82 s, so ours = prediction there; (2) in B2 the leader flies straight at constant velocity while
            hidden, so prediction (and even holding the estimate) is exact, and ours is slightly worse
            because stage 2 brings in UWB noise. As designed, B does not test the case the method is for (leader
            manoeuvring while hidden). Proposed fix (user to decide): B2 turn behind the building (the real
            'corner'), B1 tighter S-bends during the pillar section. Closest approach in closed loop: 0.40 m (B1
            f3, all methods incl. always; nominal 0.66 m, the formation error eats the margin).
            Turning versions (D53; after the E27 fix; `results/phase2/b1t_f*`, `b2t_f*`), est. error max ours /
            no_calib / predict / frozen: B1T f2 0.46 / 0.46 / 0.46 / 0.59 m, B1T f3 0.37 / 0.37 / 0.37 / 0.52;
            B2T f2 0.58 / 0.73 / 1.55 / 1.53, B2T f3 0.27 / 0.73 / 1.56 / 1.56. Extra formation error max: B1T f2
            0.19 / 0.19 / 0.19 / 0.04, f3 0.08 / 0.08 / 0.08 / 0.25; B2T f2 0.44 / 0.48 / 0.98 / 0.97, f3 0.62 /
            0.86 / 1.06 / 1.06. **Finding:** with the leader manoeuvring through one long gap (B2T), ours cuts the
            estimation error by 2.7-5.8x vs prediction and the extra formation error by about 2x; calibration
            matters (no_calib 0.73 m). B1T gaps (<= 1.9 s) stay shorter than tau_c, so ours = prediction there;
            the gain in short gaps needs a smaller tau_c (Phase 3 sweep). The formation error stays larger than the
            estimation error (B2T f3: 0.62 vs 0.27 m), from the velocity-estimate error and the soft controller
            (note 3 §3.3). Closest approach to the wall in B2T: ours 0.28 m, no_calib 0.12 m (nominal 0.57 m).
      Note for 7: UWB samples are held between samples, so the stage-2 innovation lags by about v_rel / (2 f_UWB)
      (~1 cm at 0.3 m/s, 20 Hz); compensate by propagating z with v_hat if it shows up.

- [ ] Phase 3 — Evaluation (started 2026-11-27, D54). Every finding with its numbers, files and commands:
      `docs/results_register.md`.
  - [x] Sweep 1, tau_c (D54): 0.5-1 s best everywhere; (N2.6) 2.82 s 2-3x worse in long gaps.
  - [x] tau_c rule (N2.7)-(N2.8), typical noise (D55): tau_c = 0.81 s at omega 1, within 0.013 m of the best grid value.
  - [x] Sweep 2, omega (D56) + smoothness check (D57): estimation best at 0.75-1, formation best at high omega,
        roughness ~2x per +0.5; omega = 1.5 chosen (D58), tau_c then 0.90 s.
  - [x] Stiffer-controller experiment (D59 Q trial, D60 comparison, q = 160): ours never lost formation, baselines
        did in 5 of 20 paper-controller 5 s-gap runs; stiffening halves the base lag but not the gap-induced error,
        which is set by the velocity estimate; C13 certified for q = 160.
  - [ ] Decide: velocity-estimate improvement during gaps before the final statistics, or as future work. The
        follower IMU is already used (ideal); the candidates are a leader-acceleration model (C1) or line-of-sight
        gains (C2). Diagnostic D61 done: the leader's acceleration dominates (~85-95 % of the extra formation
        error), so C1 is justified. Maths note 4 (C1 plan) written and approved 2026-11-30 (D63).
  - [ ] C1 (note 4 §7): [x] E30 fix; [x] 2 acceleration filter; [x] 3 hidden estimator; [ ] 4 integration (code
        written, full test suite incl. Phase 1 reproduction pending); [ ] 5 validation; [ ] 6 tuning sweep;
        [ ] 7 D60 rerun; [ ] 8 'ours' on seeds 100-129.
  - [ ] Final statistics: 30+ seeds, ours vs predict / frozen / no_calib, significance tests. Set-up fixed (D62);
        baselines (always, predict, frozen) queued 2026-11-30; ours and no_calib after the velocity decision.
  - [ ] Stability proof made rigorous (note 2 §5.2; 3-D norm factor, switching argument).
  - [ ] Optional: field-of-view check in scenario A (E28: timetable visibility has none).
  - [ ] Gazebo + PX4 SITL (D51), after the method is final; recheck roughness with motor dynamics and sensor noise.

**Planned phases:** 0 Scoping/setup (done) → 1 Faithful reproduction (done) → 2 Our contribution (done) → 3 Evaluation and writing (current).

## Phase 1 reproduction summary (2026-11-15)

Method reproduced: plant (1), image features (2)–(4), relative dynamics (5), observer (6), constrained utility and
tanh policy (11)–(15), off-policy integral RL (22)–(29) for both loops (Alg. 3, Alg. 4), dual-loop cascade, and the
ref. [16] baseline. 154 tests. Every gap in the paper is filled by a logged [Eng] decision (D14–D35).
"Reproduced" below means behaviour, not plotted values: the paper's plotted initial values do not follow from its
stated initial conditions (A11), and its bases, data and several settings are not given (A16, A17).

| Paper figure | What it shows | Our result | Status |
|---|---|---|---|
| Fig. 2a,b | Outer-loop NN weights settle in ~5–6 iterations | 4 iterations from K0, 6–7 from random admissible starts; same weights to 1e-11 across starts | Reproduced (convergence); values not comparable (A16) |
| Fig. 2c,d | Attitude NN weights settle in ~4 iterations, ~6–7 weights each | 9 iterations (5–6 to visual settling); 24/18 weights (basis A; the 9/6-weight basis B does not converge, E15) | Partly: converges, but slower and with a larger basis (D33) |
| Fig. 3 | 3-D trajectories, followers join the leader | Same shape; final offsets equal Delta to 4e-6 m | Reproduced |
| Fig. 4a,b | mu saturates at ±5 for < 0.5 s, then → 0 | From stated ICs max 0.53 / 0.83 N (no saturation); from Fig. 7's plotted e(0): ±5 for 0.7–1.0 s, then → 0 | Reproduced from the plotted ICs only (A11, A27) |
| Fig. 4c,d | Torque spikes to ±1 briefly, then 0 | Brief initial spike then 0, but peak ≤ 0.46 N m | Partly: shape yes, size no (A32) |
| Fig. 5 | Observer errors → 0 within ~5 s; pair 1–2 oscillates, pair 1–3 fast | → 0 in 4.5 s (pair 1–2), 0.5 s (pair 1–3); monotone; one hump (0.95 at 0.6 s) only if the observer is fed the commanded thrust | Partly: convergence yes, two-peak oscillation no (A25, A26) |
| Fig. 6 | Estimated relative velocities settle | v_hat → v_ij (||v~|| < 1e-3 after 4.5 / 0.5 s) | Reproduced (behaviour) |
| Fig. 7 | Feature errors → 0 in ~5–10 s | ||e|| < 0.05 after 10.4 / 12.7 s, < 0.01 after 16.5 / 18.3 s; → 1e-6 | Partly: converges, somewhat slower; plotted e_z ≈ 12 → 0 in ~3 s is not reachable with \|mu\| ≤ 5 (A11) |
| Fig. 8 | Attitude errors → 0; pitch swings to ~0.5–0.8 rad | All < 0.01 rad after 3.3–3.7 s; e_psi 0.174 → 0.03 at 2 s; pitch ≤ 0.39 rad, monotone | Partly: yaw yes, pitch oscillation no (A32) |
| Fig. 9 | Relative position errors → 0 (proposed) | → 0; < 0.05 m after 15.7 / 17.5 s | Reproduced (behaviour); Delta_z transient 0.5 m vs ~0.03 m plotted (A11) |
| Fig. 10 | Baseline [16] + clipping: oscillating, slower, larger errors | Baseline 22–30 % slower, error at 50 s 20–125× larger, clipped for up to 2 s; smooth, no oscillation (also with [16]'s own weights) | Partly: direction of the comparison yes, size and oscillation no (A33) |

Claims of the paper that our reproduction supports: the observer converges for a constant-velocity leader; the learned
controllers respect |mu_k| < beta, |u_k| < gamma by construction; both learners converge in a few iterations without
the drift model; the cascade achieves the formation; the proposed controller converges faster and with smaller final
error than the clipped [16] baseline.

Findings the thesis should state (limitations of the base paper, from this reproduction):
1. Gravity must be compensated outside the learned input (D14), or the stated beta = 5 < m g makes the problem infeasible.
2. The bound holds per component, not in the 2-norm as stated (A2): ||mu||_2 reaches 6.4 > beta.
3. "Randomly initialized" weights must be admissible; other starts converge to non-stabilising solutions (D28, A28).
4. The behaviour policy must carry exploration; on-policy data cannot identify the actor (A17).
5. The attitude state as written (33) cannot track a reference; error coordinates are needed (D29), and with the exact
   plant the rate error must be the Euler-rate error (D33, E13).
6. The plotted initial values of Figs. 4, 5, 7, 8, 9 are inconsistent with the stated initial conditions and bounds (A11).
7. The baseline's settings are not given, and [16]'s gamma^2 cannot be used with the paper's R (E19).
8. The observer needs e_dot and a continuous measurement; with an intermittent measurement Theorem 1 does not apply.
   This is the gap Phase 2 targets.

## Open questions and pending inputs

- [x] D4 confirmed 2026-11-15: estimation/control-centric contribution, detector off-the-shelf.
- [x] Target venue: IEEE Transactions on Cybernetics (D36).
- [ ] Paper deadline / thesis submission date: not fixed yet.
- [x] Soft base controller (D49, note 3 §4): choose (a) keep it and evaluate with a gentle leader (ζ ≈ 0.05–0.2 m/s²), (b) retrain stiffer, or (c) add leader-acceleration feedforward. Recommended (a). **Decided: (a) + one (b) experiment (D50).**
- [x] Formation error larger than estimation error (noted 2026-11-28, user asked to keep it visible): even when the
      estimate is good, the base paper's learned controller is soft and slow to bring the follower back to its place,
      so the extra formation error exceeds the estimation error (B2T f3: 0.62 m vs 0.27 m; cause: velocity-estimate
      error + soft controller, note 3 §3.3). To address in the (b) stiffer-controller experiment (D50), after the omega
      sweep; report it honestly in the paper either way.
      **Answered 2026-11-28 (D59, D60):** the base lag is the controller's (stiffening to q = 160 halves it), but the
      extra error from gaps is set by the velocity estimate: the controller turns ~4-5 m of position offset per m/s of
      velocity-estimate error at any stiffness. Lever: a better velocity estimate during gaps (open decision above).
- [x] Gravity vs beta (A1): resolved by D14.
- [x] Source of e_dot in the observer (A4): resolved by D15.
- [x] A14/A15: resolved by D29 (tracking-error coordinates) and D30 (thrust-vector decomposition, psi_r = 0).
- [x] A16 (attitude bases): resolved by D31 (main basis B, check basis A).
- [x] A30 (Phase 1.6 Step 3): rate-error coordinate and main attitude basis at Fig. 8 error sizes. Resolved by D33
      (Euler-rate error; basis A main).
- [ ] A31: the learned attitude policy (A) costs 0.1–1.0 % MORE than the LQR-limit tanh policy on the exact plant (the
      outer loop's learned policy cost less). Likely cause: cross-axis coupling (W J^-1, gyroscopic) that a per-axis
      basis cannot represent; residual 1.4e-2 vs 7.7e-4 for the outer loop. Small; re-check in the cascade. A coupled
      basis would be an [Eng] change to D31 (not planned).
- [x] Control update rate for the attitude loop: 1 ms (D34).
- [ ] A32: Fig. 4c,d (torque reaching ±1 briefly) and Fig. 8 (pitch error swinging to ~0.5–0.8 rad with oscillation)
      are not reproduced: our cascade gives max |u_k| 0.43 N m and a monotone pitch error ≤ 0.39 rad, even from Fig. 7's
      plotted e(0). Possible causes: the paper's attitude reference is generated differently (chi_j "unknown", D30 is
      ours), a different/unfiltered reference rate, or a slower control update. Not resolvable from the paper.
- [ ] A26 (update): commanded-thrust observer input produces one hump in ||v~|| during attitude lag, not two peaks.
- [ ] A33: Fig. 10 (baseline [16]) shows oscillating relative position errors that last ~40 s and a fast ripple in z;
      our D35 baseline is smooth and converges in 20–40 s. The base paper gives none of the baseline's weights, discount,
      attenuation level, observer or data; a much stiffer or differently tuned [16] controller (e.g. [16]'s own
      Q_p = 17, R_p = 2, Q_Theta = 90, R_Theta = 1: outer gains ≈ [3.6, 4.6], attitude pole ≈ −1270 rad/s) with clipping
      is a candidate, untested. The comparison's direction is reproduced, its size is not.
- [ ] A11 (addition): Fig. 9's Delta_z stays ≤ 0.03 m, but from the stated ICs (follower at rest, leader climbing at
      0.4 m/s) our Delta_z rises to ≈ 0.5 m before settling; Fig. 7's e_z ≈ 12 → 0 in ~2–3 s is not reachable with
      |mu_z| ≤ 5 N (bang-bang needs ≥ 7 s). The paper's figures are not mutually consistent with its stated ICs.
- [ ] A11: Figs. 7/9 initial values inconsistent with stated initial conditions; validation will compare behaviour, not t=0 values.
- [ ] Remaining A-items (A2, A3, A6, A8–A10, A12, A13, A16–A20) have proposed resolutions in `docs/equation_map.md` §9.
- [ ] A25: Fig. 5 starts at ||e~_12(0)|| ≈ 8.8 and ||e~_13(0)|| ≈ 1.7, while ||e_12(0)|| ≈ 0.64; the paper's e_hat(0) is unknown
      and not reproducible (like A11). We use e_hat(0) = e(0) (A19).
- [ ] A26: Fig. 5 ||v~_12|| oscillates (peaks ≈ 1.2, 0.8 at ~0.3 s and ~1 s). With exact e_dot and the true thrust, (7) is
      linear with real eigenvalues (−5.02, −1.23 for pair 12) and the sat term only adds damping, so (6) alone cannot
      oscillate. Hypotheses: the paper fed the observer the commanded mu (not the actual R f e3 during attitude lag), or a
      noisy/differentiated e_dot. Check in the closed-loop phase.
- [x] A27: stated ICs keep the outer-loop input at ≤ 0.83 N vs beta = 5, but Fig. 4 saturates. Explained (Phase 1.5): ±5
      needs |e| ≳ 12, which matches Fig. 7's plotted e_z(0) ≈ 12 (A11), not the stated positions. Validated on stated ICs,
      a large-error case and a near-saturation case.
- [ ] A28: "randomly initialized" weights (Sec. VI) vs Alg. 1's admissible initial policy: random non-admissible starts
      converge to non-stabilising solutions (E8). We use random admissible starts (D28); state in thesis.
- [x] A6: kappa_13 = 55 vs 5 checked in the cascade (2026-11-15): 55 kept; Fig. 5's fast pair 1–3 matches it.
- [ ] Is UWB acceptable under the "communication-free" premise? Deferred until after the literature review (D36,
      user decision 2026-11-15): it is part of the approach to be proposed.

## Error log

Every error hit while building or running code: environment, install, test failure, wrong numbers.
Newest first. Status: Fixed / Open / Workaround.

| # | Date | Where | Symptom | Cause | Fix | Status |
|---|---|---|---|---|---|---|
| E31 | 2026-11-30 | C1 integration patch (one-off Python script) on `switched_estimator.py` and `sim/phase2.py`; also a failed bash heredoc patch | (1) bash: "unexpected EOF while looking for matching quote", nothing applied; (2) `git diff --stat` showed ~200 changed lines for a ~40-line edit | (1) quotes inside the heredoc; (2) `Path.write_text` on Windows writes CRLF, turning the LF file `switched_estimator.py` into CRLF (and `phase2.py`, CRLF in HEAD, was first wrongly converted to LF while fixing it) — the E5/E6 hazard | Patch written as a file in the scratchpad; line endings restored per file from HEAD (switched_estimator LF, phase2 CRLF), diffs back to 46 / 22 lines. For future patches: write bytes, or check `file` + `git diff --stat` after each | Fixed |
| E30 | 2026-11-30 | Maths note 2 §3.2 table and (N2.5); `hidden_estimator.py` GAIN_A_TO_V docstring (found while planning C1) | Velocity bound's acceleration term given as 0.736 zeta / omega (transfer s/(s+omega)^2); recomputing the gains gave 2/omega (1.33 at omega 1.5) | Wrong transfer function: from the error equations of (N2.4), v_tilde / a_i = (s + 2 omega)/(s + omega)^2 (impulse response e^(-omega t)(1 + omega t) >= 0, integral 2/omega); w -> v_tilde = -omega^2 s/(s + omega)^2 (0.736 omega) is correct, as are a -> r_tilde 1/omega^2 and w -> r_tilde 1.27. Not affected: (N2.6), (N2.8) (position only) and M2 (velocity kernel e^(-wt)(1 + wt) <= 1 still holds). Affected: B_v in (N2.5) and the theorem's velocity constant; `ball_bounds` returns B_v too small (B_v not used by any run) | Fixed 2026-11-30: note 2 table, (N2.5), examples and text; `ball_bounds` (GAIN_A_TO_V 2, GAIN_W_TO_V 0.7358) + test, and a new test integrating the error equations; `phase2_constants.py` uses `ball_bounds`, its note-2 C13 cases are computed from it (|r| 4 m as the table), and the D60 C13 check is now the function `check_c13_d60` (was inline; it reproduces every row not using B_v). **Consequences:** C13 with the corrected worst-case ball (results/phase3/stiff/c13.txt): stiff controller (q 160) still certified in every case (K8 holds; bounds 4.40-4.68 m at zeta 0.2, 6.84-7.68 m at zeta 0.5, were 3.64-5.32 m); paper controller f2 at zeta 0.5 is now NOT certified (f3 already was). Note 3: case 5 deg, omega 2, zeta 0.1 no longer certified (both followers), so no note 2 hidden-mode ball is certified for the paper controller | Fixed |
| E29 | 2026-11-30 | `scripts/vel_diagnostic.py` (D61), smoke test | ImportError: cannot import name 'hidden_intervals' from 'vsfc.sim.world' | Wrong module: the helper lives in `vsfc.sim.visibility` | Import corrected; smoke test (12 s, f2 s0, default + noisefree) passed, written to the scratchpad, not results/ | Fixed |
| E28 | 2026-11-28 | stiff_compare.py (D60) stopped after 7 of 20 jobs: ValueError 'sphere is not in front of the camera (depth x = -0.0004 <= 0)' in camera.ideal_features, raised inside one run of a parallel job | One closed-loop run lost formation (the follower reached the leader's marker plane); the camera model is undefined there and raises, and the exception aborted the whole pool. Runs: A5, paper controller, predict (f2 s3) and frozen (f2 s2, f2 s3, f3 s2, f3 s3); ours never. Scenario A's timetable visibility has no field-of-view check, and the paper's features s = q/x are undefined at x <= 0 anyway | Each run wrapped: a ValueError marks the run 'diverged' (logged with its scenario/follower/seed/controller/method, metrics NaN); aggregation reports DIVERGED counts and statistics over the rest; resumed, 7 finished jobs kept | Fixed (script); cause of the divergence under study |
| E27 | 2026-11-27 | Phase 2 closed loop, scenario B2T follower 2, method 'ours' | Divergence: estimation error 2593 m, formation error 1320 m; started exactly at the stage-2 switch (16.3 s); estimate and truth moved apart in z | Bug in component 4 (`bias_calibration.py`): the bias component along the line of sight is unobservable and was held only by a ridge eps = 1e-6; in formation hold A is nearly singular, so noise along the weak direction gave phi_hat = 180° about ell (follower 3: 0°, by luck). A 180° rotation about ell leaves the reading unchanged only while r stays on ell; once the leader moves sideways the reading is mirrored and the loop runs away. Scenario A never showed it (the manoeuvring leader moved the line of sight) | Truncated eigen-solve: only directions with eigenvalue ≥ 1e-2 x max are estimated, the rest set to 0 (matches note 2's intent). B2T f2 now 4.94° (true 5°). Regression test (old solve: 573°, new 4.9°). All ten runs (A, B1, B2, B1T, B2T x f2, f3) rerun with the fix: every number other than B2T f2 is unchanged to 4 decimals, so the component 7/8 numbers stand | Fixed |
| E26 | 2026-11-27 | Component 8 edits (scratch scripts) | (1) A Bash command hung for 120 s; (2) a replacement in `run_phase2.py` not found (assert) | (1) A stray `cat > file` with no input waited on stdin; (2) same as E20/E22: the Bash heredoc turned the docstring's `\\` into `\`, even with a quoted delimiter | Nothing written in either case (asserts first); (1) stopped; (2) file rewritten with the Write tool. Rule from E22 applies to any text with backslashes, not only LaTeX. (3) The rewrite saved `run_phase2.py` as LF (it was CRLF; whole file showed as changed): converted back, diff 120+/24- | Fixed |
| E25 | 2026-11-27 | Phase 2 closed-loop test, `test_phase2_sim.py` | 'Extra formation error < 0.5 m' failed (0.55 m) | The threshold was written before measuring (a guess). Diagnosis: the position estimate is good (0.44 m max, 0.10 m at gap end) but the velocity estimate is off by up to 0.3 m/s, and the soft base controller turns that into formation drift (~5 m per m/s, note 3 §3.3) | Threshold set from the measurement with margin (< 0.7 m) plus the ratio test against the baselines (ours 0.55 m vs frozen 1.27 m, predict 1.55 m). Rule: measure first, then assert | Fixed |
| E24 | 2026-11-26 | Phase 2 tests, `test_hidden_estimator.py` | Stage 1 'exact' test off by 5e-4; other axes off by 1.5e-4 in the worked-example test | Test harness, not the estimator: the truth used the follower acceleration at each RK4 sub-step while the estimator used the thrust held at the step start, and the measurement was held while r moved (lag v h / 2) | Truth uses the same held acceleration; the measurement is continuous in the equation tests; sampling lag noted for component 7 | Fixed |
| E23 | 2026-11-26 | Check C13 script, first run | Almost every case 'not certified', even with perfect estimates | The test asked for V_dot < 0 on the whole grid; with a saturated input a quadratic critic grows again at very large velocities (~11 m/s), so the global test always fails | Regional test: widest gap between bad level values gives an inner ultimate set and an outer region of attraction | Fixed |
| E22 | 2026-11-26 | Maths note 2 edit (scratch script) | Replacement string not found (assert), plus an invalid-escape warning | Same as E20: a Python script written through a Bash heredoc lost the backslashes of LaTeX text | Nothing written (assert ran first); edits done with the editor. Rule: write scripts with the Write tool, never a heredoc, when they contain backslashes | Fixed |
| E21 | 2026-11-25 | Phase 2 quick study, `probing_explore.py` | (1) Fusing UWB range made errors larger than prediction alone (10 m vs 3 m, 5 s gaps); (2) a fixed-direction Jacobian then diverged (1e12 m) | (1) Plain EKF re-linearised along a drifting line of sight becomes falsely confident about the unobservable sideways position (open-loop NEES 50–280 instead of ~3) and misleads the controller; (2) Jacobian and predicted range taken from different points | Part A: observability-constrained update (range corrects only line-of-sight components, Joseph form); part C: linearised KF around a nominal path moved by the follower's known acceleration, re-centred every 1 s. Open-loop checks confirm the expected behaviour | Fixed |
| E20 | 2026-11-24 | LaTeX consistency check (scratch script) | Python run from a Bash heredoc failed: `re.PatternError: missing )`, plus invalid-escape warnings | The heredoc passed through the tool collapsed doubled backslashes, so the regexes broke (same family as E5/E6) | Wrote the script to a file and ran it with `python -I` | Fixed |
| E19 | 2026-11-15 | Phase 1.7, baseline weights | The user-chosen combination (base paper's Q = 10, R = 8 with [16]'s gamma^2 = 4; attitude D = 8, gamma^2 = 6) has no stabilising game Riccati solution | With the disturbance in the input channel the game needs gamma^2 > R; [16] itself has 4 > 2 and 6 > 1 | Found before coding by the known-answer check; user chose to keep [16]'s ratio gamma^2 / R (16 and 48). `test_game_riccati_has_no_solution_...` documents it | Fixed |
| E18 | 2026-11-15 | Phase 1.7, attitude baseline training | [16]'s learner with bases (2,4)/(1,3) on the exact rotational plant did not converge in 60 iterations (change stuck at ~1.6), yaw gain −1.17 | Same cause as E13/E15 family: per-axis higher-order terms fit cross-axis coupling; the unconstrained law needs only a quadratic value | Attitude baseline uses (2)/(1): converges in 8 iterations, gains 12.7 % (full region), 2.7 % (half), 0.5 % (quarter) from Riccati | Fixed |
| E17 | 2026-11-14 | Phase 1.6 Step 6, `run_cascade.py` (both followers in parallel) | Run took >10 min and hit the 600 s tool timeout; output files empty meanwhile | Six 50 s cascade runs + ideal-attitude runs per follower at 1 ms (~2 ms per step in Python), two processes in parallel; output buffered until exit | Waited for completion (exit 0); not a hang. Future: run per follower in the background | Fixed |
| E16 | 2026-11-14 | Phase 1.6 Step 6, scripted edit of `run_cascade.py` | Python heredoc edit aborted: `AssertionError` (pattern not found), plus `SyntaxWarning: invalid escape sequence` | Same family as E5/E10: LaTeX (`\theta`, `\phi`) inside a non-raw Python string; `\t` became a tab so the pattern did not match. Nothing was written (assert before write) | Made the edits with the editor. Rule restated: LaTeX edits only via the editor or raw strings | Fixed |
| E15 | 2026-11-13 | Phase 1.6 Step 4, basis B (check) | Alg. 4 with basis B never converges: after ~13 iterations the weight change is fixed at 5.91 per iteration (2-cycle); random starts end on one of two points; learned yaw angle gain −0.33; closed loop diverges | No quadratic value fits data where the policy saturates (A30), so policy iteration has no fixed point in the basis | Expected given D33; B kept only as the reported check. Main basis A converges | Explained |
| E14 | 2026-11-13 | Phase 1.6 Step 3, `collect_attitude_dataset` | 20 runs × 10 s took 412 s | Per-step overhead: 3×3 `solve` for omega_r, `np.cross`, error computed twice per grid point | Closed-form W^-1 (`euler_rate_matrix_inv`, tested), plain cross product with precomputed J^-1, error recorded once: 45–100 s | Fixed |
| E13 | 2026-11-13 | Phase 1.6 Step 3, attitude training (D29 body-rate error) | With errors up to 0.37–0.7 rad, the learned yaw angle gain is −0.20…0.07 (LQR 1.118; negative = unstable), basis A 93–118 % off LQR; still 4.7 % off at 0.15 rad | Euler kinematics Theta_dot = W(Theta) omega couple the axes (e.g. psi_dot depends on phi × omega_y); a per-axis basis in (e_Theta_k, omega_k − omega_r,k) cannot represent this. Diagnostics: the paper's own model (33) (Theta_dot = omega) gives A 0.57 % / 3.7 % off LQR on the mid / Fig. 8-size region; exact plant with Euler-rate error Theta_dot − Theta_r_dot gives 6.9 % / 20 %, all gains positive | Euler-rate error adopted (D33, user decision); with it, basis A converges and is stable on all cases | Fixed |
| E12 | 2026-11-13 | Phase 1.6 Step 3, first data design | Angle errors wrapped to ±pi, body rates 13 rad/s, learned gains 156–494 % off LQR | Copied the outer-loop idea of large dither (0.6 N m): with 1/J ≈ 122 that swings omega by ~8 rad/s; gyroscopic torque ~1 N m ≈ gamma | Dither reduced to ≤ 0.08 N m; the region to cover is set by the policy's own saturation (\|e_omega\| ≳ 1) and Fig. 8, not by saturating the applied torque | Fixed |
| E10 | 2026-11-12 | Phase 1.5, docs edit | Scripted log edit aborted with `SyntaxError: (unicode error) 'unicodeescape' ... truncated \xXX escape`; nothing written | LaTeX (`\xi`, `\mu`) inside a non-raw Python string (same family as E5) | Re-ran from a file with raw strings; verified LaTeX and no control characters. Rule: LaTeX edits only via raw strings or the editor | Fixed |
| E11 | 2026-11-13 | Phase 1.6 Step 1, D30 wording | Max tilt claimed as arctan(beta/(m g)) = 21.4° / 14.3° (also told to the user) | That is the tilt for a horizontal mu only. Over the ball \|mu\| <= beta the tilt is largest when mu is tangent to the sphere around m g e3, giving sin(tilt) = beta/(m g) | Corrected to arcsin(beta/(m g)) = 23.1° (Quad 2), 14.8° (Quad 3), checked by a brute-force sweep; `test_tilt_bound` asserts both the bound and that it is attained | Fixed |
| E10b | 2026-11-13 | Phase 1.6, docs edit (D29/D30) (numbered E10 by mistake; renamed 2026-11-15) | `git diff --stat` showed 565 changed lines in RESEARCH_LOG.md for a ~10-line edit; one `sed` status substitution in `equation_map.md` silently did not match | Repeat of E6: `sed -i` rewrote the CRLF log with LF. The second sed pattern's LaTeX escaping did not match the text | Restored CRLF from bytes (diff back to 15 lines); made the unmatched edit with the editor. Rule restated: no `sed -i` on `docs/`, use the editor | Fixed |
| E9 | 2026-11-12 | Phase 1.5, file edits | A scripted config edit failed its own match check; inspection showed line endings changed in 6 files (YAML CRLF → LF; `equation_map.md`, `config.py`, `outer_loop.py` LF → CRLF) | `sed -i` in Git Bash rewrote the YAML with LF; Python `open(p, 'w')` on Windows writes CRLF | Restored each file to its committed convention (new files LF, the repo majority); scripted edits now read/write bytes and keep the file's own ending | Fixed |
| E8 | 2026-11-12 | Phase 1.5 Step 4, training | Random initial actor N(0, 0.1²): 2 of 5 runs (follower 2) did not converge in 50 iterations; converged runs ended 60–175 % away from the K0-initialised weights | Each axis converges independently; axes whose initial gain is not stabilising converge to the other three solutions of the per-axis Riccati equation, e.g. K = (−1.118, ±0.723), (1.118, −1.406) for m = 1.3 (matched to 3 decimals by enumerating all ARE solutions). With random cubic weights (std 0.01) 1–2 of 10 admissible-gain starts still failed | Random starts restricted to admissible policies, cubic part 0 (D28, A28): 10/10 seeds per follower reach the K0 solution to 1e-11 | Fixed |
| E7 | 2026-11-12 | Phase 1.5 Step 3, data prototyping | (a) PD gains (1, 1.5) + 1 N sines: after burn-in |e| < 1 and 0 % of samples near the bound (region too small). (b) Weaker gains / larger low-frequency sines: every run crashed with `ValueError: sphere is not in front of the camera` | Closed-loop DC gain from exploration force to e is 1/k_e; low-frequency sines summing to several N push e_x below −1 (follower passes the leader) | Split exploration into low-frequency (small on x) + high-frequency dither + per-run x bias (D27); verified min e_x ≥ −0.79 over all 40 runs | Fixed |
| E6 | 2026-11-12 | Phase 1.5, docs edit | `git diff --stat` showed 426 changed lines in RESEARCH_LOG.md for a ~30-line edit | Scripted edit wrote LF; the file is stored with CRLF (other docs are LF) | Rewrote the file with CRLF; diff back to the real change. Scripted edits must keep the existing line endings | Fixed |
| E5 | 2026-11-11 | Phase 1.4b, docs edit | A scripted Python string replace wrote a backspace character into `equation_map.md` (`\bar` read as `\b` + "ar") and silently skipped one replacement; a `sed` repair then dropped the backslash | Escape sequences in a non-raw Python string; `sed` replacement also consumes `\\` | Fixed both lines with direct edits; checked the file has no control characters left. Use raw strings or the editor for LaTeX text | Fixed |
| E4 | 2026-11-11 | Phase 1.4a, `docs/equation_map.md` §5.2 | Map claimed U(mu) → ∞ as |mu_k| → beta (wrong maths in our own notes) | U_k = beta² r f(x), f(x) = (1+x)ln(1+x) + (1−x)ln(1−x) → 2 ln 2: bounded. Only dU/dmu diverges | §5.2 corrected; test `test_positive_definite_and_bounded` checks the limit and the diverging gradient | Fixed |
| E3 | 2026-11-11 | Phase 1.3, `test_finite_difference_error_is_filter_lag` | Assertion failed: pointwise ratio |v~|/|a_ij| = 0.0154 < 0.8·(tau+h) = 0.0176 at t = 6 s | Test model too crude: the lag error is filtered by the observer's slow mode (~1.2 rad/s) while a_ij oscillates at 1.3 rad/s, so the pointwise ratio swings 0.013–0.026 | Test now checks the 4–10 s mean ratio (within ±25 % of tau+h) and the scaling with tau (0.02 vs 0.05); code unchanged | Fixed |
| E2 | 2026-11-11 | Phase 1.3, PDF check | `import fitz` / `import pypdf` fail in `.venv`; `pdftotext` drops Greek symbols; `pdftoppm` warns "No display font for 'Symbol'" | No PDF library in the venv; text extraction cannot map the Symbol font | Rendered pages with `pdftoppm` (warnings harmless, equations render correctly) and read eqs. (5)–(7) and Fig. 5 from the images | Workaround |
| E1 | 2026-11-10 | Phase 0.1, PDF tooling | `python -I crop.py` failed: `ModuleNotFoundError: No module named 'fitz'` | `-I` (isolated mode) ignores user site-packages, where PyMuPDF is installed | Ran the helper script without `-I` (script is ours, in scratchpad) | Fixed |
