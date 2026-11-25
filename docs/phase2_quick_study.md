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

## Addendum 2026-11-25 — direction sensing (D44)

Two methods added: **predict_range_dir** (UWB range + direction during gaps, unbiased angle noise) and
**predict_range_dir_bias** (same plus a constant angle bias per run that the filter does not know). Direction
accuracy from F15/C12: 15° (ReLoki-level) and 5° (closer to the ~2.4° lab figure of C12). Same grid, same paired
seeds. Data: `results/explore_probing/summary_direction.csv` (15°, bias 10°) and `summary_direction_5deg.csv`
(5°, bias 3°).

Max estimation error during gaps / max formation error (m), mean of 10 seeds:

| a (m/s²) | T_hidden (s) | range only (A) | + direction 15° | + dir. 15°, 10° bias | + direction 5° | + dir. 5°, 3° bias |
|---|---|---|---|---|---|---|
| 0.5 | 0.5 | 0.18 / 0.30 | 0.33 / 0.31 | 0.44 / 0.34 | 0.18 / 0.29 | 0.29 / 0.30 |
| 0.5 | 2 | 0.70 / 0.71 | 0.72 / 0.64 | 1.49 / 1.33 | 0.34 / 0.37 | 0.52 / 0.56 |
| 0.5 | 5 | 1.95 / 1.96 | 0.93 / 0.71 | 1.57 / 1.74 | 0.38 / 0.40 | 0.56 / 0.65 |
| 1 | 0.5 | 0.26 / 0.55 | 0.43 / 0.55 | 0.63 / 0.62 | 0.26 / 0.52 | 0.42 / 0.54 |
| 1 | 2 | 1.31 / 1.35 | 0.99 / 0.91 | 1.66 / 1.70 | 0.41 / 0.61 | 0.58 / 0.74 |
| 1 | 3 | 2.45 / 2.45 | 1.14 / 1.00 | 1.76 / 1.89 | 0.42 / 0.64 | 0.62 / 0.78 |
| 1 | 5 | 4.62 / 4.69 | 1.19 / 1.01 | 1.81 / 1.99 | 0.44 / 0.64 | 0.63 / 0.86 |

Findings:

6. **Direction sensing does what D44 needs: the error stops growing with the gap length.** Range-only error
   keeps growing (4.6 m at 5 s, a = 1); with direction it levels off (≈1.2 m at 15°, ≈0.44 m at 5°).
7. **The level is set by the direction accuracy**, roughly distance × angle error (4 m × 15° ≈ 1 m;
   4 m × 5° ≈ 0.35 m). With 5° the follower keeps the formation within ~0.4–0.9 m for any gap tested.
8. **For short gaps (≤ 1–2 s) prediction is as good or better** than a 15° direction sensor; the noisy direction
   even adds error at 0.5–1 s. A switched estimator that leans on prediction early in a gap and on direction later
   would get the best of both: error ≈ min(prediction drift, direction bound). This is also a clean shape for the
   theorem.
9. **An unknown bias is the main risk**: 10° of bias costs ~0.6–0.8 m, and with a calm leader it is worse than
   range only. Proposal: **calibrate the UWB direction bias with the camera while the leader is visible** (the
   camera gives the true direction then), and use the corrected direction during gaps. Not yet tested.

Gate C7 web search (2026-11-25): no paper found that combines a camera with UWB direction for communication-free
formation, and none with a proof for the out-of-view case. Candidates C8–C12 then read (review file F17, D46):
gate passes for now; the closest paper (C8, active camera + UWB range + VIO formation) communicates and has no proof.
