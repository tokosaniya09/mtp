# Gap statement and hypothesis (one page)

Version 3, 2026-11-25 (approach D44, design D45, novelty gate D46). Replaces version 2 (D43, A + C with
probing), which is kept in git history. Built from the score card in `docs/literature_review.md` §0.2 and the
quick study `docs/phase2_quick_study.md`.
**Status: approved by the user 2026-11-26.** The novelty check C7 passed on 2026-11-25 (D46); repeat the search
before submission.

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
| Closed-loop control of one quadrotor with intermittent target measurements | Liang et al. 2023 (B11, B12); Cui et al. 2024 (B13); Chen et al. 2019 (B9, general systems) | Switched-systems proofs (dwell time, Markov switching, fast/slow switching) | One vehicle, no formation; prediction only, so the allowed gap is limited; no UWB |
| Closed-loop tracking with a recovery manoeuvre | Li et al. 2026 (B4) | Average-dwell-time proof; hardware | One pursuer; flies back to regain sight instead of estimating |
| Vision-based UAV formation with dropouts | Angadi et al. 2026 (A7) | Formation; Kalman filter bridges dropouts | No proof, gap length not analysed |
| Vision + UWB (+ VIO) relative estimation and formation | Xu et al. 2020 (C1); Zhang et al. 2022 (C8); Güler & Yıldırım 2023 (C9) | Camera and UWB range fused; estimate kept when the camera loses the target | **Exchange data between vehicles**; UWB gives range only; no proof for the out-of-view case |
| UWB-only relative localization, no explicit communication | Güler et al. 2018/2021 (C3a); ReLoki 2024 (C7) | Several antennas give direction as well as range | No camera, no proof for a formation; direction is coarse (~15° on a small drone) |

## 3. The gap

Each ingredient exists, but never together. To our knowledge, **no work gives a communication-free, vision-based
quadrotor formation controller whose formation error is provably bounded while the leader is not visible, for
hidden periods of any length, by using UWB range and direction to the leader during those periods.**

**Why range alone is not enough (F11, maths note).** Range gives distance, not direction: with the leader 4 m
ahead, a 1 m sideways move of the leader changes the range by only 0.12 m. Keeping formation (flying parallel to
the leader) is exactly the motion that gives no direction information. Moving on purpose to make range
informative (probing) was tried and does not pay off under the thrust limit: one probe cycle takes 2–4 s, too
slow for a manoeuvring leader (quick study, findings 3–4). So the follower needs a direct measurement of
direction while the camera is blind.

**Why direction from UWB is plausible and what it costs.** UWB angle-of-arrival (or several antennas on one
vehicle) measures the direction through obstacles that block the camera. It is coarse: ~15° on a 65 g array
(ReLoki), ~2.4° in a lab (C12), and its error models do not carry over to new environments (C12), so an unknown
bias must be expected. While the leader is visible, the camera gives the true direction, which can be used to
estimate that bias.

## 4. Hypothesis (to be proved and tested; not a result) [Ours]

**H5 — main claim (replaces H4).** Extend the base paper's observer and input-constrained controller with
(i) a predictor of the leader's relative motion (leader model + the follower's IMU) and (ii) corrections from
UWB range and direction while the leader is hidden, weighted so that prediction dominates early in a hidden
period and the direction measurement later (D45). Then the estimation and formation errors stay bounded **for
hidden periods of any length**, with an ultimate bound of about
min(prediction drift, distance × direction error). Only the visible periods need a minimum length (for the
observer to converge and the bias estimate to update).

**H6 — bias calibration.** Estimating the UWB direction bias from the camera while the leader is visible
shrinks the bound in H5 from (distance × (bias + noise)) towards (distance × noise).

Quick-study evidence (simplified kinematics, 10 seeds; not a paper result): for 5 s gaps and a leader turning at
1 m/s², the worst estimation error was 4.6 m with range only, 1.2 m with a 15° direction sensor and 0.44 m with a
5° one; prediction alone was as good or better for gaps up to 1–2 s; a 10° unknown bias added ~0.6–0.8 m.

## 5. How we will test it

- **Theory:** switched-systems analysis (template B9; additive-jump average-dwell-time form of B4 because the
  base observer converges only to a ball, check C1) giving a minimum visible time and a bound that does not
  depend on the hidden time.
- **Simulation (our Phase 1 code as the base):** occlusion model that hides the leader; a **manoeuvring** leader
  (the base paper's leader flies at constant velocity, F10); sweeps of gap length, direction noise and bias;
  30+ seeds. Compare: the base paper as-is, frozen estimate, camera-only prediction, prediction + range, ours
  without bias calibration, ours.
- **Metrics:** formation error (RMS and maximum), estimation error, error versus gap length, input saturation.
- **What would disprove H5:** the bound grows with the gap length in closed loop, or is no better than
  prediction + range for realistic direction accuracy (≥ 15°).

## 6. Risks that could change this statement

| Check | Risk | Plan |
|---|---|---|
| C1 | The base observer converges only to a ball, not exponentially | Use the additive-jump dwell-time form (B4); first maths task |
| C3 | Reviewers may count UWB ranging as communication | Argue as C3a: the responder is cooperative hardware like the sphere marker and carries no state data |
| Direction accuracy | Real UWB direction may be worse than assumed, worse at some elevations, worse in non-line-of-sight (unstudied) | Report results as a function of direction error; state the bound in terms of it |
| Bias not constant | The bias may depend on direction and environment (C7, C12) | Model it as slowly varying; test drift in simulation |
| Field of view of the antenna | The direction sensor works best within ±45° (C12); a leader that leaves the camera view may also leave this cone | Analyse the formation geometry; note as a limitation |
| Overlap | A paper we have not found has all the points | Repeat the search before submission (C7) |
