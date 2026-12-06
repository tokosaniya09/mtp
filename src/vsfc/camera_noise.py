"""Noisy camera for the camera-noise check (Phase 3, K-c); maths note 7, (N7.1)-(N7.2).

[Eng] The main runs use an exact camera (D15): every step the estimators get the true feature error e and its true rate
e_dot. This module replaces that with a camera that

- takes a frame every `every` simulation steps while the leader is visible (f_c ~ rate_hz; ZOH between frames),
- measures the sphere centre with pinhole-camera noise (N7.1), in the camera frame cF_j (x = depth along the optical
  axis): lateral std  sigma_lat = x sigma_px / f_px,  depth std  sigma_x = x^2 sigma_px / (f_px R_s),
  with f_px = focal / pitch the focal length in pixels and R_s the sphere radius (the depth comes from the apparent
  radius rho = f_px R_s / x of the sphere, the direction from its centroid);
- computes e_dot from the noisy frames with the filtered finite difference of D15/D20 (N7.2), run at the frame rate
  (vel_mode 'diff', note 7), or with the camera velocity filter of maths note 8 (vel_mode 'kf', (N8.1)-(N8.3)): a
  constant-leader-acceleration Kalman filter on the frames, driven by the follower's own acceleration (IMU, the
  thrust vector passed to `step`), that smooths the noisy depth much more than the lateral directions (D85, D86).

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
from vsfc.dynamics import E3

VEL_MODES = ("diff", "kf")


def _ca_transition(dt: float, q: float) -> tuple[np.ndarray, np.ndarray]:
    """(N6.2) exact (F, Q) over dt for x = [r, v, a] (9,), jerk PSD q (m^2/s^5); same as kalman_baseline 'ca'."""
    F1 = np.array([[1.0, dt, dt * dt / 2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
    Q1 = q * np.array([[dt ** 5 / 20, dt ** 4 / 8, dt ** 3 / 6],
                       [dt ** 4 / 8, dt ** 3 / 3, dt ** 2 / 2],
                       [dt ** 3 / 6, dt ** 2 / 2, dt]])
    I3 = np.eye(3)
    return np.kron(F1, I3), np.kron(Q1, I3)


class NoisyCamera:
    """sigma_px: detector noise (px, centroid and radius); rate_hz: frame rate; tau_d: differentiator time constant
    (s); h: simulation step (s); focal (m), pitch (m/px), sphere_radius (m); x_star (m), s_star (3,): feature
    definition (D19); seed: noise stream.
    vel_mode: 'diff' (N7.2) or 'kf' (note 8, (N8.1)-(N8.3)); for 'kf': q_jerk (m^2/s^5), mass (kg) and g (m/s^2) of
    the follower (to turn the thrust vector into its acceleration), sigma_v0 (m/s) / sigma_a0 (m/s^2) start stds."""

    def __init__(self, x_star: float, s_star: np.ndarray, sigma_px: float, rate_hz: float, tau_d: float, h: float,
                 focal: float, pitch: float = 3.0e-6, sphere_radius: float = 0.1, seed: int = 0,
                 vel_mode: str = "diff", q_jerk: float = 0.013, mass: float | None = None, g: float | None = None,
                 sigma_v0: float = 0.2, sigma_a0: float = 0.2):
        if sigma_px < 0.0:
            raise ValueError(f"sigma_px must be >= 0, got {sigma_px}")
        if not (rate_hz > 0.0 and h > 0.0 and focal > 0.0 and pitch > 0.0 and sphere_radius > 0.0):
            raise ValueError("rate_hz, h, focal, pitch and sphere_radius must be > 0")
        if vel_mode not in VEL_MODES:
            raise ValueError(f"vel_mode must be one of {VEL_MODES}")
        if vel_mode == "kf" and not (mass and mass > 0.0 and g is not None):
            raise ValueError("vel_mode 'kf' needs the follower mass and g")
        self.vel_mode = vel_mode
        self.h = float(h)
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
        if vel_mode == "kf":                                      # note 8
            self.mass, self.g = float(mass), float(g)
            self.F_dt, self.Q_dt = _ca_transition(self.dt, q_jerk)     # covariance, frame to frame (N8.3)
            self.F_h = _ca_transition(self.h, q_jerk)[0]                # mean, every step (N8.2)
            self.B_h = np.vstack([self.h ** 2 / 2 * np.eye(3), self.h * np.eye(3), np.zeros((3, 3))])
            self.sigma_v0, self.sigma_a0 = float(sigma_v0), float(sigma_a0)
            self.H = np.eye(3, 9)
            self.x = self.P = None

    # ---- note 8: filter state and its steady-state accuracy ----
    @property
    def filter_state(self) -> tuple[np.ndarray, np.ndarray] | None:
        """'kf' mode: the filter's (relative velocity m/s, leader acceleration m/s^2), virtual frame; else None."""
        if self.vel_mode != "kf" or self.x is None:
            return None
        return self.x[3:6].copy(), self.x[6:9].copy()

    def steady_state_std(self, depth: float) -> tuple[float, float]:
        """'kf' mode, note 8 §7: steady-state posterior std (velocity m/s, acceleration m/s^2) of the filter on the
        depth axis (the noisiest) at the given depth (m), from the discrete Riccati equation."""
        from scipy.linalg import solve_discrete_are
        F1, Q1 = self.F_dt[::3, ::3], self.Q_dt[::3, ::3]         # one axis of the Kronecker structure
        s_x = self.sigmas(depth)[0]
        Hm = np.array([[1.0, 0.0, 0.0]])
        P = solve_discrete_are(F1.T, Hm.T, Q1, np.array([[s_x ** 2]]))
        K = P @ Hm.T / (Hm @ P @ Hm.T + s_x ** 2)
        Pp = (np.eye(3) - K @ Hm) @ P
        return float(np.sqrt(Pp[1, 1])), float(np.sqrt(Pp[2, 2]))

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
        """First visible step (t = 0 or re-acquisition): take a frame now, restart (N7.2) from e_dot0 (1/s), or for
        'kf' restart the filter at the frame with v = x* e_dot0, a = 0 (note 8 §3)."""
        self._frame(e_true, R_j)
        self.e_dot_m = self.diff.reset(self.e_m, e_dot0)
        if self.vel_mode == "kf":
            self.x = np.concatenate([self.r_m, self.x_star * np.asarray(e_dot0, float), np.zeros(3)])
            self.P = np.zeros((9, 9))
            self.P[0:3, 0:3] = self.R_c
            self.P[3:6, 3:6] = self.sigma_v0 ** 2 * np.eye(3)
            self.P[6:9, 6:9] = self.sigma_a0 ** 2 * np.eye(3)
            self.e_dot_m = self.x[3:6] / self.x_star
        self._count = 0
        return True

    def step(self, e_true: np.ndarray, R_j: np.ndarray, thrust_vec: np.ndarray | None = None) -> bool:
        """A later visible step: a new frame every `every` steps (returns True then), else the last one is held.
        'kf': thrust_vec = R_j f_Tj e3 (N) applied over the step just ended (ZOH); the mean is propagated (N8.2)
        every step (None: follower acceleration taken as zero) and updated with each frame (N8.3)."""
        if self.vel_mode == "kf":
            u = np.zeros(3) if thrust_vec is None else -self.g * E3 + np.asarray(thrust_vec, float) / self.mass
            self.x = self.F_h @ self.x + self.B_h @ u
        self._count += 1
        if self._count < self.every:
            if self.vel_mode == "kf":
                self.e_dot_m = self.x[3:6] / self.x_star
            return False
        self._count = 0
        self._frame(e_true, R_j)
        if self.vel_mode == "diff":
            self.e_dot_m = self.diff.update(self.e_m)
        else:
            self.P = self.F_dt @ self.P @ self.F_dt.T + self.Q_dt
            R = self.covariance(self.x[0:3], R_j)                  # at the predicted position (E39)
            S = self.H @ self.P @ self.H.T + R
            K = np.linalg.solve(S, self.H @ self.P).T
            self.x = self.x + K @ (self.r_m - self.H @ self.x)
            IKH = np.eye(9) - K @ self.H
            self.P = IKH @ self.P @ IKH.T + K @ R @ K.T
            self.P = 0.5 * (self.P + self.P.T)
            self.e_dot_m = self.x[3:6] / self.x_star
        return True
