# Maths note 7 — Camera-noise check (Phase 3, K-c)

Status: approved by the user 2026-12-04 (D81: σ_px 0.5 main + 1.0 subset; KF position only; no predict/frozen in
the 30-seed runs); code and tests done (§6), runs pending the user's yes for each. Labels: [Paper] base paper, [Eng] engineering
decision, [Ours] contribution, [Derived] derived here, [Std] standard textbook result.

## 1. Why this check

Every run so far uses an **exact camera**: while the leader is visible, the simulator hands each estimator the true
feature error e and its true rate ė (D15, "exact"; limitation L2). Three things use the camera:

| User | Camera input | Where |
|---|---|---|
| base observer, paper eq. (6) [Paper] | e and ė (through ẽ and ρ) | `observer.py` |
| C1 acceleration filter (N4.1) [Ours] | v_m = x* ė | `acceleration_filter.py` |
| Kalman baselines kf / kf_cv (K1) [Eng] | y_c = [x* (e + s*); x* ė] at 50 Hz, with assumed σ_cp = 0.02 m, σ_cv = 0.05 m/s | `kalman_baseline.py` |
| controller while visible [Paper] | e | `switched_estimator.delta` |

The exact ė is what flatters the Kalman filter most (register K5, F10): the filter treats it as a velocity measurement
with 5 cm/s noise, so it knows the leader's velocity almost perfectly whenever the leader is visible. No real camera
measures velocity; it must be computed from successive frames, and that amplifies the noise. This check gives every
method the same realistic camera and asks how much of the Kalman filter's formation advantage (F18: 14/20 cases,
0.02-0.18 m) survives. It also tests our own method: the paper's observer and C1's filter also use ė.

## 2. Camera measurement model (N7.1) [Eng, Derived]

The camera sees the leader's sphere. It measures the sphere's **direction** from the centre of its image and its
**distance** from the size of its image.

| Symbol | Meaning | Value / shape | Units | Source |
|---|---|---|---|---|
| f | focal length | 3.2e-3 | m | [Paper] Sec. VI |
| p | pixel pitch | 3.0e-6 | m | [Eng] K7-a (typical small camera) |
| f_px = f / p | focal length in pixels | 1067 | px | [Derived] |
| R_s | sphere radius | 0.1 | m | [Eng] A9 |
| c_r = {}^c q_ij | sphere centre in the camera frame cF_j, x = depth along the optical axis | (3,) | m | [Paper] eq. (2) |
| x = c_r[0] | depth | ≈ 4.2 (|Δ| = 4.24) | m | |
| ρ = f_px R_s / x | sphere radius in the image | ≈ 25 at 4.24 m | px | [Std] pinhole |
| σ_px | pixel noise of the detector (centroid and radius) | K7-a: 0.5 (typical), 1.0 (poor) | px | [Eng] |
| f_c | camera frame rate | K7-a: 30 | Hz | [Eng] |

Per frame, independent zero-mean Gaussian errors, in the camera frame:

    lateral (y, z):  σ_lat = x σ_px / f_px        (centroid error of σ_px pixels, seen from depth x)
    depth   (x):     σ_x   = x² σ_px / (f_px R_s)  (from ρ = f_px R_s / x:  dx = -(x² / (f_px R_s)) dρ)     (N7.1)

    c_r_m = c_r + n_c,   n_c ~ N(0, diag(σ_x², σ_lat², σ_lat²)),   {}^v r_m = R_j c_r_m   (virtual frame, as e)
    e_m = {}^v r_m / x* - s*

At 4.24 m: σ_px 0.5 px gives σ_lat = 2.0 mm and σ_x = 8.4 cm; 1.0 px gives 4.0 mm and 16.9 cm. **The distance is
about 40 times noisier than the direction.** That is physical: the sphere is only ~25 px in radius, so half a
pixel of edge error is 2 % of the range. Between frames the last frame is held (ZOH), as the UWB is (D44).

Left out (stated as limitations): motion blur, latency, outliers / false detections, lens distortion, and the
elliptical sphere image (A8).

## 3. Camera velocity (N7.2) [Eng]

ė is computed from the noisy frames with the existing filtered finite difference (`differentiator.py`, D15/D20),
run at the frame rate: d_k = (e_m,k - e_m,k-1) f_c,  ė_m,k = a ė_m,k-1 + (1 - a) d_k,  a = τ_d / (τ_d + 1/f_c).

Noise gain (Monte Carlo, white input, 20 000 samples; std of ė per 1 m of position noise, then times σ):

| f_c | τ_d (s) | gain (1/s) | lag ≈ τ_d + 1/(2 f_c) (s) | depth-velocity noise at σ_px 0.5 (m/s) |
|---|---|---|---|---|
| 30 Hz | 0.05 | 13.4 | 0.07 | 1.1 |
| 30 Hz | 0.1 | 8.1 | 0.12 | 0.68 |
| 30 Hz | 0.2 | 4.4 | 0.22 | 0.37 |
| 30 Hz | 0.5 | 1.9 | 0.52 | 0.16 |

The lateral velocity noise is 40 times smaller (≈ 0.01-0.03 m/s). So a camera-derived velocity is good sideways and
poor along the line of sight, and τ_d trades noise against lag. K7-b: pick τ_d by a short 5-seed check on our
method (values 0.1, 0.2, 0.5 s), as earlier tunings (D54-D58); the same ė then goes to every method.

## 4. What each method gets (K7-c)

All methods see the same noisy frames (same seed, same noise sequence):
- base observer (6) and the controller: e_m and ė_m (paper's design needs ė; nothing else changes);
- C1 filter (N4.1): v_m = x* ė_m;
- bias calibrator (N2.8): the camera direction from e_m (lateral noise only, small);
- handovers: e_hat <- e_m;
- **Kalman filters, proposal (i) [Std]: camera position only**, y_c = {}^v r_m with the true camera covariance
  R_c = R_j diag(σ_x², σ_lat², σ_lat²) R_jᵀ, **with the depth x taken from the KF's own predicted position**
  (standard EKF practice; E39: taking x from the measurement biases the depth low, because σ_x² grows as x⁴ and
  frames that read far are down-weighted: -8 mm at 4.1 m and 0.5 px in test T-N6). This is how a Kalman filter is normally
  built on a camera: it estimates the velocity itself from its model instead of from differenced frames, and it
  knows the exact noise levels (an advantage for it, as with the UWB in note 6). Alternative (ii): keep
  y_c = [r_m; x* ė_m] with the velocity noise from §3. (ii) is not standard (the differenced velocity has
  correlated errors that the filter would treat as white) and would handicap the KF, so (i) is the fair choice.
- KF q (D73) was chosen with the exact camera. With a noisy camera the best q may move, so to be fair to the KF:
  re-check kf q and kf_cv q on seeds 0-4 at σ_px 0.5 (the D73 grid around the chosen values).

## 5. Runs (each only after the user's yes)

| Step | What | Size | Time (charger in, 7 workers) |
|---|---|---|---|
| 1 | Code + tests (§6); exact camera must reproduce every earlier run bit-for-bit | — | — |
| 2 | τ_d check, ours_c1t, τ_d in {0.1, 0.2, 0.5}, σ_px 0.5; scenarios A2, A5, B1T, B2T, seeds 0-4 | 40 jobs x 4 runs | ~1.5 h |
| 3 | KF q re-check at σ_px 0.5 (kf: 0.004, 0.013, 0.04; kf_cv: 0.04, 0.13, 0.4) | 2 x 40 jobs x 4 runs | ~3 h |
| 4 | 30-seed comparison at σ_px 0.5: always, ours_c1t, kf, kf_cv, no_calib_c1t on the D62 cases (main + robust, 20 cases) | 3000 runs | ~20 h (2-3 nights) |
| 5 | Optional: the same at σ_px 1.0 on a subset (main A5, B2T; robust A5) | ~900 runs | ~6 h |

predict and frozen are left out of step 4 (they are far behind; F20) unless the user wants them (+1200 runs, ~8 h).
Results go into a new folder `results/phase3/camnoise/` so the exact-camera tables stay intact.

## 6. Implementation and tests (after approval)

- `src/vsfc/camera_noise.py` [Eng]: `NoisyCamera(sigma_px, rate_hz, tau_d, f, pitch, R_s, rng)` with
  `measure(t, e_true, R_j)` → (e_m, ė_m), sampling at f_c and holding between frames; plant-agnostic (rule 10).
- `sim/phase2.py`: optional `camera` argument; None = exact camera (unchanged path).
- `kalman_baseline.py`: camera position-only measurement with a supplied covariance (proposal (i)).
- `run_phase2.py` / `final_stats.py`: `--cam-px`, `--cam-hz`, `--cam-tau`; output folder for the noise runs.
- Tests: T-N1 sample std per axis matches (N7.1) within 3 % (Monte Carlo); T-N2 σ_px = 0 reproduces the exact
  camera run bit-for-bit (ZOH aside: with σ_px = 0 the exact path is used); T-N3 values are held between frames and
  change only at 1/f_c; T-N4 the depth noise lies along the rotated optical axis; T-N5 the differentiator's noise
  gain matches §3; T-N6 the KF position-only update with R_c is unbiased on a static target.
