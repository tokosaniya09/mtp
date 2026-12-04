"""Noisy camera for the camera-noise check (Phase 3, K-c); maths note 7, (N7.1)-(N7.2).

[Eng] The main runs use an exact camera (D15): every step the estimators get the true feature error e and its true rate
e_dot. This module replaces that with a camera that

- takes a frame every `every` simulation steps while the leader is visible (f_c ~ rate_hz; ZOH between frames),
- measures the sphere centre with pinhole-camera noise (N7.1), in the camera frame cF_j (x = depth along the optical
  axis): lateral std  sigma_lat = x sigma_px / f_px,  depth std  sigma_x = x^2 sigma_px / (f_px R_s),
  with f_px = focal / pitch the focal length in pixels and R_s the sphere radius (the depth comes from the apparent
  radius rho = f_px R_s / x of the sphere, the direction from its centroid);
- computes e_dot from the noisy frames with the filtered finite difference of D15/D20 (N7.2), run at the frame rate.

Frames: {}^v r = x* (e + s*) is the sphere centre relative to the follower in the virtual frame vF_j (axes of the
inertial frame, paper eq. (2), D19); {}^c r = R_j^T {}^v r in the camera frame (camera axes = body axes, as
camera.py). The noise is drawn in cF_j and rotated back: {}^v r_m = R_j ({}^c r + n_c).

Interface (plant-agnostic, working rule 10): the simulator calls `start` on the first visible step after a gap (or at
t = 0), then `step` on every later visible step; after either, `e_m`, `e_dot_m`, `r_m` (virtual frame, m) and `R_c`
(its covariance in the virtual frame, m^2, from the measured depth: what an estimator could know) hold the current
frame. `start` restarts the differentiator from the caller's velocity guess (the estimator's v_hat / x*, [Eng] note 7
§4), because a camera that has just found the leader again has no frame-to-frame rate yet.
"""

from __future__ import annotations

import numpy as np

from vsfc.differentiator import FilteredDifferentiator


class NoisyCamera:
    """sigma_px: detector noise (px, centroid and radius); rate_hz: frame rate; tau_d: differentiator time constant
    (s); h: simulation step (s); focal (m), pitch (m/px), sphere_radius (m); x_star (m), s_star (3,): feature
    definition (D19); seed: noise stream."""

    def __init__(self, x_star: float, s_star: np.ndarray, sigma_px: float, rate_hz: float, tau_d: float, h: float,
                 focal: float, pitch: float = 3.0e-6, sphere_radius: float = 0.1, seed: int = 0):
        if sigma_px < 0.0:
            raise ValueError(f"sigma_px must be >= 0, got {sigma_px}")
        if not (rate_hz > 0.0 and h > 0.0 and focal > 0.0 and pitch > 0.0 and sphere_radius > 0.0):
            raise ValueError("rate_hz, h, focal, pitch and sphere_radius must be > 0")
        self.x_star, self.s_star = float(x_star), np.asarray(s_star, float)
        self.sigma_px = float(sigma_px)
        self.every = max(1, int(round(1.0 / (rate_hz * h))))     # steps per frame (30 Hz, 1 ms: 33 -> 30.3 Hz)
        self.dt = self.every * h                                  # actual frame period (s)
        self.f_px = focal / pitch
        self.R_s = float(sphere_radius)
        self.rng = np.random.default_rng(seed)
        self.diff = FilteredDifferentiator(self.dt, tau_d)
        self._count = 0
        self.e_m = self.e_dot_m = self.r_m = self.R_c = None

    # ---- (N7.1) ----
    def sigmas(self, depth: float) -> tuple[float, float]:
        """(sigma_x depth std, sigma_lat lateral std) in m at depth x (m)."""
        return depth ** 2 * self.sigma_px / (self.f_px * self.R_s), depth * self.sigma_px / self.f_px

    def covariance(self, r_v: np.ndarray, R_j: np.ndarray) -> np.ndarray:
        """Covariance (3, 3) m^2 of a frame in the virtual frame, at the depth of r_v (virtual frame, m)."""
        depth = float((R_j.T @ np.asarray(r_v, float))[0])
        s_x, s_lat = self.sigmas(depth)
        return R_j @ np.diag([s_x ** 2, s_lat ** 2, s_lat ** 2]) @ R_j.T

    def _frame(self, e_true: np.ndarray, R_j: np.ndarray) -> None:
        r_v = self.x_star * (np.asarray(e_true, float) + self.s_star)
        c = R_j.T @ r_v
        if not c[0] > 0.0:                                        # as camera._check_in_front (E28)
            raise ValueError(f"sphere is not in front of the camera (depth x = {c[0]} <= 0)")
        s_x, s_lat = self.sigmas(float(c[0]))
        n = self.rng.standard_normal(3) * np.array([s_x, s_lat, s_lat])
        self.r_m = R_j @ (c + n)
        self.R_c = self.covariance(self.r_m, R_j)
        self.e_m = self.r_m / self.x_star - self.s_star

    # ---- simulator interface ----
    def start(self, e_true: np.ndarray, R_j: np.ndarray, e_dot0: np.ndarray) -> bool:
        """First visible step (t = 0 or re-acquisition): take a frame now, restart (N7.2) from e_dot0 (1/s)."""
        self._frame(e_true, R_j)
        self.e_dot_m = self.diff.reset(self.e_m, e_dot0)
        self._count = 0
        return True

    def step(self, e_true: np.ndarray, R_j: np.ndarray) -> bool:
        """A later visible step: a new frame every `every` steps (returns True then), else the last one is held."""
        self._count += 1
        if self._count < self.every:
            return False
        self._count = 0
        self._frame(e_true, R_j)
        self.e_dot_m = self.diff.update(self.e_m)
        return True
