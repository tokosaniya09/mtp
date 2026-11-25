# Phase 2 quick study — does probing (part C of D43) pay off? (2026-11-25)

**[Eng] exploratory study, not a paper result.** Code: `src/vsfc/sim/probing_explore.py` (model, 5 tests in
`tests/test_probing_explore.py`), `scripts/explore_probing.py` (sweep). Data: `results/explore_probing/summary.csv`.
Maths behind it: `docs/phase2_maths_note.md`.

## Set-up (all [Eng] unless marked)

- Relative translational kinematics, ideal attitude loop; follower acceleration limited to beta/m = 5/1.3 m/s²
  ([Paper] values, deviation from hover D14). Desired relative position 4 m ahead ([Paper] x*).
- Leader: smooth manoeuvres (two sinusoids per axis, 0.1–0.4 Hz) with acceleration bound a = 0, 0.5, 1 m/s².
- Visibility: 5 s visible, then 4 cycles of (hidden T_hidden, visible 3 s); T_hidden = 0.5, 1, 2, 3, 5 s.
- Sensors: camera position noise 0.05 m at 33 Hz (while visible); UWB range noise 0.10 m at 20 Hz; IMU bias
  0.02 m/s². Values are assumptions, to be sourced.
- One Kalman filter for all methods; PD formation controller on the estimate.
- Methods during a gap: **frozen** (estimate held, B1c-style), **predict** (camera-only Kalman prediction,
  A7/B6-style), **predict_range** (part A: + UWB range, along the line of sight only), **predict_range_probe**
  (part C: + circle probe of radius 0.3 m with half the thrust budget, triggered when the sideways std > 0.15 m).
- 10 paired seeds per cell (same leader and noise for every method).

## Results (mean over seeds; m)

`est` = max estimation error during gaps, `side` = its sideways part, `form` = max formation error.

| a (m/s²) | T_hidden (s) | frozen est / form | predict est / form | + range (A) est / form | + probe (C) est / form |
|---|---|---|---|---|---|
| 0 | 2 | 0.28 / 0.32 | 0.16 / 0.14 | 0.12 / 0.11 | 0.12 / 0.22 |
| 0 | 5 | 6.00 / 7.38 | 0.45 / 0.45 | 0.40 / 0.39 | 0.44 / 0.81 |
| 0.5 | 1 | 0.46 / 0.45 | 0.39 / 0.44 | 0.38 / 0.44 | 0.38 / 0.84 |
| 0.5 | 2 | 1.44 / 1.45 | 0.87 / 0.90 | 0.70 / 0.71 | 0.83 / 1.05 |
| 0.5 | 3 | 2.98 / 3.53 | 1.43 / 1.46 | 1.22 / 1.22 | 1.45 / 1.30 |
| 0.5 | 5 | 22.80 / 37.26 | 2.38 / 2.40 | 1.95 / 1.96 | 1.87 / 1.81 |
| 1 | 2 | 2.53 / 2.83 | 1.62 / 1.70 | 1.31 / 1.35 | 1.49 / 1.45 |
| 1 | 3 | 5.44 / 7.19 | 2.63 / 2.72 | 2.45 / 2.45 | 2.65 / 2.34 |
| 1 | 5 | 68.96 / 94.69 | 4.47 / 4.55 | 4.62 / 4.69 | 4.33 / 4.13 |

Full table (all gap lengths, sideways errors, probing time share) in the CSV.

## Findings

1. **Freezing the estimate is dangerous in closed loop.** The controller keeps acting on a stale estimate; with
   5 s gaps the formation error reaches tens of metres. Any prediction is far better.
2. **Part A (range) helps modestly.** With a = 0.5 m/s² it lowers the formation error by about 15–20 % (e.g.
   T = 2 s: 0.90 → 0.71 m; T = 5 s: 2.40 → 1.96 m); with a = 1 m/s² and long gaps there is no clear gain. The
   remaining error is almost all **sideways** (`est ≈ side`), as the maths note predicts.
3. **Part C (probing) does not pay off in this set-up.** It does not reduce the estimation error, and the probe
   itself adds formation error when the leader is calm (a = 0, T = 5 s: 0.39 → 0.81 m). The only gains are small
   and within seed noise (a = 1, T = 5 s: 4.69 → 4.13 m).
4. **Why (separate open-loop checks):** with a constant-velocity leader and an existing 1 m sideways error,
   range + probing does correct it (about 0.67 → 0.17 m after 4 s with 0.03 m UWB noise), so the physics and the
   estimator work. But the follower must learn sideways **position and velocity**, which takes a full probe cycle
   (2–4 s under the thrust limit), while a manoeuvring leader adds new sideways error continuously. Starting from a
   good estimate, probing did not help for any leader acceleration from 0.05 to 0.5 m/s² or UWB noise 0.03–0.1 m.
5. **Estimator lesson (E21):** a plain EKF that fuses range becomes falsely confident about the sideways position
   (NEES ≈ 50–280 instead of ≈ 3) and then misleads the controller. Range must be fused in an
   observability-aware way (here: correction only along the line of sight).

## Limits of this study

Simplified kinematics, one probe design (circle, 0.3 m, half thrust, one trigger), Kalman-type estimators only (a
batch or particle estimator might extract a little more), 10 seeds, assumed sensor noise. These limits could
change the numbers but are unlikely to change finding 4, which follows from the time scales.

## Consequence for D43

H4 (probing gives longer allowed gaps) is **not supported**. Under D43 the fallback is A. A decision is needed on
how to replace the novelty of C (see the session summary / research log).
