"""Kalman filter baseline (D72); maths note 6, eqs. (N6.1)-(N6.4).

[Eng] baseline, not our contribution. A continuous-discrete Kalman filter that fuses the same data as our estimator:
the camera while visible (relative position and velocity), the bias-corrected UWB position z = d b_c (N2.1) always,
and the follower IMU (its own acceleration) as the input. Missing camera samples are simply skipped (Kalman filtering
with intermittent observations); there is no mode switch and no tau_c.

Models (note 6 §2), state in the virtual frame (axes of the inertial frame):
    'ca'  x = [r, v, a] (9,):  r_dot = v,  v_dot = a + u,  a_dot = w_J,  E[w_J w_J^T] = q I3 delta   (N6.1)
    'cv'  x = [r, v]    (6,):  r_dot = v,  v_dot = u + w_a,               E[w_a w_a^T] = q I3 delta
    u = -g e3 + R_j f_Tj e3 / m_j (minus the follower's acceleration, as (N2.2)); r = x* (e + s*) m; v m/s; a m/s^2.
Covariance prediction with the exact discretisation (N6.2); UWB covariance (N6.3); Joseph-form update (N6.4).

Interface: the same as `SwitchedEstimator` (begin_step / uwb_sample / derivatives / delta), plus `after_uwb`, which
applies the UWB update to the integrated state. Estimator state in the simulator, z (7 + n):
    z[0:7]  = [e_hat, v_hat, zeta_hat]   the controller's slots: base observer (6) while visible (paper), the KF's
                                         estimate while hidden (e_hat = r_hat / x* - s*, v_hat = v_hat_kf)
    z[7:]   = KF mean (n = 9 'ca', 6 'cv'); its covariance P is held here (not integrated).
Handovers as ours (note 6 §5): hidden -> visible e_hat <- camera, v_hat kept, zeta_hat runs again.
Camera measurement, `cam_mode`:
    'pos_vel' (default, exact camera D15): y_c = [r; v] from e and e_dot at cam_rate_hz with R_cam (K1, note 6 §4)
    'pos'     (camera-noise check K-c, maths note 7 §4, proposal (i)): position only, one update per new camera
              frame through `camera_frame(z, r_m, R_c)` with the frame's true covariance; the KF estimates the
              velocity itself (no differenced frames).
Plant-agnostic (working rule 10).
"""

from __future__ import annotations

import numpy as np

from vsfc.bias_calibration import DirectionBiasCalibrator
from vsfc.dynamics import E3
from vsfc.observer import AdaptiveVelocityObserver
from vsfc.uwb import corrected_position

MODELS = {"ca": 3, "cv": 2}          # model -> derivatives per axis in the state


def transition(model: str, h: float, q: float) -> tuple[np.ndarray, np.ndarray]:
    """(N6.2): exact (F, Q_d) over a step h (s) for the chain of integrators, full size (3k, 3k), state ordered
    [r (3), v (3), (a (3))]. q: jerk PSD m^2/s^5 ('ca') or acceleration PSD m^2/s^3 ('cv')."""
    if model == "ca":
        F1 = np.array([[1.0, h, h * h / 2], [0.0, 1.0, h], [0.0, 0.0, 1.0]])
        Q1 = q * np.array([[h ** 5 / 20, h ** 4 / 8, h ** 3 / 6],
                           [h ** 4 / 8, h ** 3 / 3, h ** 2 / 2],
                           [h ** 3 / 6, h ** 2 / 2, h]])
    elif model == "cv":
        F1 = np.array([[1.0, h], [0.0, 1.0]])
        Q1 = q * np.array([[h ** 3 / 3, h ** 2 / 2], [h ** 2 / 2, h]])
    else:
        raise ValueError(f"model must be one of {tuple(MODELS)}")
    I3 = np.eye(3)
    return np.kron(F1, I3), np.kron(Q1, I3)


def uwb_covariance(z: np.ndarray, sigma_d: float, sigma_theta: float) -> np.ndarray:
    """(N6.3): R_u = sigma_d^2 ell ell^T + |z|^2 (sigma_theta^2 / 2)(I - ell ell^T), ell = z / |z|; (3, 3) m^2.
    sigma_d: range std (m); sigma_theta: RMS total direction angle (rad), per perpendicular axis sigma_theta/sqrt 2."""
    z = np.asarray(z, float)
    n = float(np.linalg.norm(z))
    ell = z / n
    L = np.outer(ell, ell)
    return sigma_d ** 2 * L + n * n * sigma_theta ** 2 / 2.0 * (np.eye(3) - L)


def kf_update(x: np.ndarray, P: np.ndarray, y: np.ndarray, H: np.ndarray, R: np.ndarray):
    """(N6.4), Joseph form: returns (x+, P+)."""
    S = H @ P @ H.T + R
    K = np.linalg.solve(S, H @ P).T          # P H^T S^-1 (S, P symmetric)
    x = x + K @ (y - H @ x)
    IKH = np.eye(len(x)) - K @ H
    P = IKH @ P @ IKH.T + K @ R @ K.T
    return x, 0.5 * (P + P.T)


class KalmanBaselineEstimator:
    """model 'ca' / 'cv'; q process-noise PSD (see `transition`); sigma_d m, sigma_theta rad (UWB, (N6.3));
    sigma_cp m, sigma_cv m/s, cam_rate_hz (camera measurement K1, [Eng] note 6 §4); p0 = (std r m, std v m/s,
    std a m/s^2) initial covariance; h: simulation step (s) for the covariance prediction."""

    def __init__(self, observer: AdaptiveVelocityObserver, s_star: np.ndarray, x_star: float, m_j: float, g: float,
                 model: str, q: float, sigma_d: float, sigma_theta: float, h: float, sigma_cp: float = 0.02,
                 sigma_cv: float = 0.05, cam_rate_hz: float = 50.0, p0=(0.1, 0.2, 0.2), calibrate: bool = True,
                 calibrator: DirectionBiasCalibrator | None = None, cam_mode: str = "pos_vel"):
        if model not in MODELS:
            raise ValueError(f"model must be one of {tuple(MODELS)}")
        if cam_mode not in ("pos_vel", "pos"):
            raise ValueError("cam_mode must be 'pos_vel' or 'pos'")
        self.cam_mode = cam_mode
        self.observer, self.s_star, self.x_star = observer, np.asarray(s_star, float), float(x_star)
        self.m_j, self.g, self.model, self.q = float(m_j), float(g), model, float(q)
        self.sigma_d, self.sigma_theta = float(sigma_d), float(sigma_theta)
        self.n = 3 * MODELS[model]
        self.n_states = 7 + self.n
        self.h = float(h)
        self.F, self.Q = transition(model, self.h, self.q)
        self.R_cam = np.diag([sigma_cp ** 2] * 3 + [sigma_cv ** 2] * 3)
        self.H_cam = np.eye(6, self.n)
        self.H_uwb = np.eye(3, self.n)
        self.cam_period = 1.0 / cam_rate_hz
        self.P0 = np.diag(np.repeat(np.asarray(p0, float)[:MODELS[model]] ** 2, 3))
        self.calibrate = calibrate
        self.calibrator = calibrator or DirectionBiasCalibrator()
        self.P: np.ndarray | None = None          # None until the first step (initialisation)
        self.t_P = 0.0                            # time P refers to
        self.t_cam = -np.inf                      # last camera update
        self.visible = True
        self.e_last = None
        self.z_meas: np.ndarray | None = None     # pending UWB position sample (applied by after_uwb)

    # ---- helpers ----
    def _sync(self, z: np.ndarray) -> np.ndarray:
        """Controller slots from the KF mean: e_hat = r / x* - s*, v_hat = v."""
        z[0:3] = z[7:10] / self.x_star - self.s_star
        z[3:6] = z[10:13]
        return z

    def _predict_cov(self, t: float) -> None:
        n_steps = int(round((t - self.t_P) / self.h))
        for _ in range(n_steps):
            self.P = self.F @ self.P @ self.F.T + self.Q
        self.t_P = t

    # ---- discrete events (between integration steps) ----
    def begin_step(self, t: float, visible: bool, z: np.ndarray, e_meas: np.ndarray | None,
                   e_dot_meas: np.ndarray | None = None) -> np.ndarray:
        """Mode changes, covariance prediction to t and camera update (K1) at t. Returns the updated state."""
        z = np.asarray(z, float).copy()
        if self.P is None:                                       # initialise from the camera (or the observer slots)
            if visible:
                z[7:10] = self.x_star * (np.asarray(e_meas, float) + self.s_star)
                z[10:13] = self.x_star * np.asarray(e_dot_meas, float)
            else:
                z[7:10] = self.x_star * (z[0:3] + self.s_star)
                z[10:13] = z[3:6]
            self.P, self.t_P = self.P0.copy(), t
        self._predict_cov(t)
        if visible:
            e_meas = np.asarray(e_meas, float)
            if not self.visible:                                 # hidden -> visible: e_hat <- camera, v_hat kept
                z[0:3] = e_meas
            if self.cam_mode == "pos_vel" and (t - self.t_cam >= self.cam_period - 1e-9 or not self.visible):
                y = np.concatenate([self.x_star * (e_meas + self.s_star), self.x_star * np.asarray(e_dot_meas, float)])
                z[7:], self.P = kf_update(z[7:], self.P, y, self.H_cam, self.R_cam)
                self.t_cam = t
            self.e_last = e_meas
        else:
            if self.visible:                                     # visible -> hidden
                self.z_meas = None
            z = self._sync(z)
        self.visible = bool(visible)
        return z

    def camera_frame(self, z: np.ndarray, r_m: np.ndarray, R_c) -> np.ndarray:
        """'pos' mode: one new camera frame, relative position r_m (virtual frame, m), as a position measurement of
        the KF mean (note 7 §4). Called after begin_step (P already predicted to t). No-op in 'pos_vel' mode.

        R_c: covariance (3, 3) m^2, or a function r -> covariance, which is then evaluated at the KF's predicted
        position (standard EKF practice). [Eng] E39: evaluating the camera covariance at the measurement biases the
        depth low, because the depth variance grows as x^4 and far frames are down-weighted (-8 mm at 4.1 m, 0.5 px)."""
        if self.cam_mode != "pos" or self.P is None:
            return z
        z = np.asarray(z, float).copy()
        R = R_c(z[7:10].copy()) if callable(R_c) else np.asarray(R_c, float)
        z[7:], self.P = kf_update(z[7:], self.P, np.asarray(r_m, float), self.H_uwb, R)
        return z

    def uwb_sample(self, d: float, b: np.ndarray, R_j: np.ndarray) -> None:
        """One UWB sample: calibrator update while visible (as ours), then the corrected position (N2.1) is queued
        for `after_uwb`."""
        if self.visible and self.calibrate and self.e_last is not None:
            self.calibrator.update(b, self.e_last + self.s_star, R_j)
        phi_hat = self.calibrator.estimate if self.calibrate else np.zeros(3)
        self.z_meas = corrected_position(d, b, R_j, phi_hat)

    def after_uwb(self, z: np.ndarray) -> np.ndarray:
        """Apply the queued UWB sample (K2) to the KF mean in z; resync the controller slots while hidden."""
        if self.z_meas is None or self.P is None:
            return z
        z = np.asarray(z, float).copy()
        R = uwb_covariance(self.z_meas, self.sigma_d, self.sigma_theta)
        z[7:], self.P = kf_update(z[7:], self.P, self.z_meas, self.H_uwb, R)
        self.z_meas = None
        return z if self.visible else self._sync(z)

    # ---- continuous part (inside the integration step) ----
    def derivatives(self, t: float, z: np.ndarray, e_meas: np.ndarray | None, e_dot_meas: np.ndarray | None,
                    thrust_vec: np.ndarray) -> np.ndarray:
        """z_dot: KF mean by (N6.1) without noise; controller slots by the base observer (6) while visible and as
        the KF mean (so they stay in sync) while hidden."""
        out = np.zeros(self.n_states)
        u = -self.g * E3 + np.asarray(thrust_vec, float) / self.m_j
        v = z[10:13]
        acc = u + (z[13:16] if self.model == "ca" else 0.0)
        out[7:10], out[10:13] = v, acc                           # a_dot = 0 ('ca')
        if self.visible:
            out[0:7] = self.observer.derivatives(z[0:7], e_meas, e_dot_meas, thrust_vec)
        else:
            out[0:3], out[3:6] = v / self.x_star, acc
        return out

    def delta(self, z: np.ndarray, e_meas: np.ndarray | None) -> np.ndarray:
        """Controller state: [e, v_hat] while visible (paper), [e_hat, v_hat] while hidden."""
        e = np.asarray(e_meas, float) if self.visible else z[0:3]
        return np.concatenate([e, z[3:6]])

    @property
    def a_slice(self) -> slice | None:
        """Where the leader-acceleration estimate sits in z ('ca' only)."""
        return slice(13, 16) if self.model == "ca" else None
