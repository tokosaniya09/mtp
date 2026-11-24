# Gap statement and hypothesis (one page)

Version 1, 2026-11-24 (D41). Built from Draft 2 of `docs/literature_review.md` §7 and the score card §0.2.
**Status: draft, waiting for the user's approval.** It stays provisional until the last overlap check (B7, B8,
papers citing B2/B4, check C3) finds no paper with all five points; that check runs alongside Phase 2.

## 1. Problem

A follower quadrotor holds a formation with its leader using only its onboard camera, with no data exchanged
between vehicles [Paper: base paper A0]. The base paper's observer and controller assume the leader is **always
visible**: the observer is driven by the measured image feature and its derivative, so when the leader is
occluded or leaves the field of view, the observer has no input (A4 in `docs/equation_map.md`), and nothing in
the paper says what happens to the formation. In real flight the leader is lost regularly (obstacles, other
drones, detector failures, field-of-view exits).

## 2. What exists (papers we have read)

| Line of work | Example | Has | Lacks |
|---|---|---|---|
| Estimation with intermittent visual measurements, switched-systems proofs | Parikh et al. 2014 (B1c); 2018 (B2, abstract) | Dwell-time bounds on the estimation error; prediction during gaps (B2) | No controller, no formation, camera only |
| Closed-loop tracking with intermittent visibility | Li et al. 2026 (B4) | Average-dwell-time proof of the tracking error; hardware | One pursuer, no formation; flies a recovery maneuver instead of estimating; no UWB |
| Vision-based UAV leader-follower formation with dropouts | Angadi et al. 2026 (A7) | Formation; Kalman filter bridges dropouts | No proof, gap length not analysed |
| Visual servoing with feature loss | Wang et al. 2026 (B6) | Kalman prediction of image features | Static target, no proof for dropouts |
| Vision–IMU–UWB relative estimation for swarms | Xu et al. 2020 (C1) | All three sensors; estimate kept outside the field of view | Broadcasts data between drones; no proof; no control |

## 3. The gap

Each ingredient exists, but never together. To our knowledge, **no work gives a communication-free, vision-based
quadrotor formation controller whose formation error is provably bounded across periods when the leader is not
visible, using prediction of the leader's motion and UWB range to the leader while it is unseen.**

## 4. Hypothesis (to be proved and tested; not a result) [Ours]

**Main (H3).** Extend the base paper's observer and constrained controller with (i) a predictor of the leader's
relative motion, driven by the follower's IMU, while the leader is hidden, and (ii) a correction from the UWB
range during the hidden periods. Then the **formation error stays bounded** whenever the visible and hidden
periods satisfy explicit dwell-time conditions, and those conditions allow **longer hidden periods** than:

- (a) the base paper's observer with the estimate frozen during the gap (the B1c-style baseline);
- (b) camera-only prediction, i.e. a Kalman filter with no UWB (the A7/B6-style baseline).

**Supporting claims.** H1: prediction alone already lengthens the allowed gap compared with freezing (known for
estimation, F4; new here inside the closed formation loop). H2: UWB range bounds the error along the
line of sight for any gap length, while the error across the line of sight still grows (to be confirmed by C4).

## 5. How we will test it

- **Theory:** a switched-systems theorem (template from B1c, average-dwell-time form from B4/B2) giving the
  visible/hidden time conditions and the final error bound for the closed loop.
- **Simulation (our Phase 1 code as the base):** occlusion model that hides the leader; sweep of hidden-period
  length and frequency; 30+ seeds; compare our method with baselines (a) and (b), and with the base paper as-is.
- **Metrics:** formation error (RMS and maximum), estimation error, longest gap survived before the error
  exceeds a set limit, input saturation.
- **What would disprove H3:** no improvement over baseline (b), or a proof that only holds for gaps too short to
  matter in practice.

## 6. Risks that could change this statement

| Check | Risk | Plan |
|---|---|---|
| C1 | The base paper's observer converges only to a small ball (boundary-layer sign term), not exponentially, so the B1c template does not apply directly | Prove an "ultimately bounded" version of the dwell-time theorem: first maths task of Phase 2 |
| C3 | Reviewers may count UWB two-way ranging as communication | Find papers that use UWB for ranging only; argue that the radio carries timestamps, not state data |
| C4 | Range gives distance, not direction | State exactly which error directions UWB bounds; claim only that |
| Overlap | A paper we have not read yet has all five points | Finish the overlap check; if one exists, narrow the contribution (for example to the proof or the constrained-input case) |
