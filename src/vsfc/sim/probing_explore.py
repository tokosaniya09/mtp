"""Quick exploratory study for D43 (approach A + C): does active probing help during visual gaps?

[Eng] exploratory model, NOT the paper's model. It answers one question before we invest in proofs:
with a manoeuvring leader and visual gaps, how large do the estimation and formation errors get when, during a
gap, the follower (i) freezes its estimate, (ii) predicts, (iii) predicts and fuses UWB range, (iv) predicts,
fuses UWB range and probes sideways? See docs/phase2_maths_note.md (sections 2-5) for the maths.

Simplifications (all [Eng], to be replaced by the real cascade in Phase 2 proper):
- Relative translational kinematics only: r = leader marker - follower, r_ddot = a_leader - a_follower.
  The follower's acceleration is the commanded one (ideal attitude loop), |a_follower| <= beta/m.
- One estimator for all methods: a Kalman filter on x = [r, v] with the follower's own acceleration (IMU, with a
  small bias) as known input and the leader's acceleration as process noise. While visible it fuses camera
  position measurements; this stands in for the base paper's observer (6) (the comparison is between gap
  strategies, which all share the same visible-mode estimator).
- Formation controller: PD on the estimated relative position, tracking r* (+ the probe offset when probing).
- Probing: a circle of radius rho around the estimated line of sight, switched on during a gap when the
  estimated sideways standard deviation exceeds a threshold; off when the leader is seen again.

Plant-agnostic in spirit: the estimator and controller only see measurements and return accelerations.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

METHODS = ("frozen", "predict", "predict_range", "predict_range_probe", "predict_range_dir", "predict_range_dir_bias")
# predict_range_dir: D44 option, UWB gives range AND direction (angle of arrival) during gaps, unbiased angle noise.
# predict_range_dir_bias: same with a constant per-run angle bias the filter does not know about (F15: real AoA
# errors depend on geometry, so they behave partly like biases).


@dataclass(frozen=True)
class ExploreParams:
    """All numbers of the study. Sources: [Paper] where marked, otherwise [Eng] assumptions."""

    dt: float = 0.01                      # [Eng] simulation and filter step, s
    x_star: float = 4.0                   # [Paper] desired depth x* (A9/A10), m
    a_max: float = 5.0 / 1.3              # [Paper] beta / m_2 = 5 N / 1.3 kg, m/s^2 (deviation from hover, D14)
    kp: float = 1.0                       # [Eng] PD formation gains (relative position), 1/s^2
    kd: float = 1.8                       # [Eng] 1/s (damping ratio 0.9)
    cam_rate: float = 33.3                # [Eng] camera rate, Hz
    cam_sigma: float = 0.05               # [Eng] camera position noise (per axis), m
    uwb_rate: float = 20.0                # [Eng] UWB ranging rate, Hz
    uwb_sigma: float = 0.10               # [Eng] UWB range noise, m (order of typical UWB figures; to source)
    imu_bias: float = 0.02                # [Eng] accelerometer bias magnitude, m/s^2 (random direction)
    q_floor: float = 0.05                 # [Eng] minimum process-noise acceleration level, m/s^2
    probe_rho: float = 0.3                # [Eng] probe radius, m (maths note sec. 5)
    probe_share: float = 0.5              # [Eng] share of a_max given to probing (maths note sec. 5)
    probe_trigger: float = 0.15           # [Eng] sideways std that switches probing on, m
    aoa_sigma_deg: float = 15.0           # [Eng] UWB direction error, total RMS angle, deg (F15: ReLoki ~15 deg avg)
    aoa_bias_deg: float = 10.0            # [Eng] constant direction bias per run for the *_bias method, deg
    t_first_visible: float = 5.0          # [Eng] initial visible period, s
    t_visible: float = 3.0                # [Eng] visible period between gaps, s
    n_gaps: int = 4                       # [Eng] gaps per run

    @property
    def probe_accel(self) -> float:
        return self.probe_share * self.a_max

    @property
    def probe_omega(self) -> float:
        return float(np.sqrt(self.probe_accel / self.probe_rho))


def leader_acceleration(rng: np.random.Generator, a_leader: float, n_steps: int, dt: float) -> np.ndarray:
    """[Eng] Smooth manoeuvring leader: sum of two sinusoids per axis (0.1-0.4 Hz), scaled so max |a| = a_leader."""
    t = np.arange(n_steps) * dt
    if a_leader == 0.0:
        return np.zeros((n_steps, 3))
    freqs = rng.uniform(0.1, 0.4, (3, 2))
    phases = rng.uniform(0.0, 2 * np.pi, (3, 2))
    amps = rng.uniform(0.5, 1.0, (3, 2))
    a = (amps[None] * np.sin(2 * np.pi * freqs[None] * t[:, None, None] + phases[None])).sum(axis=2)
    return a * (a_leader / np.max(np.linalg.norm(a, axis=1)))


def visible(t: float, p: ExploreParams, t_hidden: float) -> bool:
    """Visibility schedule: visible for t_first_visible, then n_gaps cycles of (hidden t_hidden, visible t_visible)."""
    if t < p.t_first_visible:
        return True
    phase = (t - p.t_first_visible) % (t_hidden + p.t_visible)
    return phase >= t_hidden


@dataclass
class RelativeKF:
    """Kalman filter on x = [r (3), v (3)], r_ddot = a_leader - a_follower; a_follower is the known input."""

    dt: float
    q: float                                  # leader acceleration spectral level, (m/s^2)^2 * s
    x: np.ndarray = field(default_factory=lambda: np.zeros(6))
    P: np.ndarray = field(default_factory=lambda: np.eye(6) * 1e-4)

    def __post_init__(self) -> None:
        dt, I3 = self.dt, np.eye(3)
        self.F = np.block([[I3, dt * I3], [np.zeros((3, 3)), I3]])
        self.Q = self.q * np.block([[dt**3 / 3 * I3, dt**2 / 2 * I3], [dt**2 / 2 * I3, dt * I3]])

    def predict(self, a_follower: np.ndarray) -> None:
        dt = self.dt
        self.x[:3] += self.x[3:] * dt - 0.5 * a_follower * dt**2
        self.x[3:] += -a_follower * dt
        self.P = self.F @ self.P @ self.F.T + self.Q

    def _update(self, innov: np.ndarray, H: np.ndarray, R: np.ndarray, gain_proj: np.ndarray | None = None) -> None:
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        if gain_proj is not None:       # observability-constrained update: restrict the correction to a subspace
            K = gain_proj @ K
        self.x = self.x + K @ innov
        IKH = np.eye(6) - K @ H         # Joseph form: valid for any gain, keeps P symmetric positive definite
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T

    def update_range_los(self, d: float, sigma: float) -> None:
        """[Eng] Observability-constrained range update (E21): without probing the sideways position is
        unobservable from range (maths note sec. 3), so the correction is restricted to the line-of-sight
        components of position and velocity; the sideways estimate and its covariance are left to the predictor."""
        r = self.x[:3]
        rn = np.linalg.norm(r)
        ell = r / rn
        L = np.outer(ell, ell)
        proj = np.block([[L, np.zeros((3, 3))], [np.zeros((3, 3)), L]])
        H = np.hstack([ell, np.zeros(3)])[None, :]
        self._update(np.array([d - rn]), H, np.array([[sigma**2]]), gain_proj=proj)

    def update_position(self, z: np.ndarray, sigma: float = 0.0, R: np.ndarray | None = None) -> None:
        """Position measurement z = r + noise, covariance sigma^2 I or a full matrix R."""
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        self._update(z - self.x[:3], H, sigma**2 * np.eye(3) if R is None else R)

    def update_range(self, d: float, sigma: float, r_nom: np.ndarray | None = None) -> None:
        """Range update.

        r_nom is None: standard EKF (linearised at the current estimate). Used while the camera also measures.
        r_nom given: [Eng] linearised Kalman filter around a nominal relative trajectory (E21). Re-linearising the
        EKF at every step along a drifting line of sight made it falsely confident about the sideways position
        (open-loop NEES ~50 instead of ~3); linearising around a nominal path that moves only with the follower's
        known motion keeps an unobservable direction unobservable and lets probing add real information. The
        predicted range is the first-order expansion around r_nom, consistent with the Jacobian.
        """
        r = self.x[:3]
        if r_nom is None:
            rn = np.linalg.norm(r)
            ell, pred = r / rn, rn
        else:
            nn = np.linalg.norm(r_nom)
            ell = r_nom / nn
            pred = nn + ell @ (r - r_nom)
        H = np.hstack([ell, np.zeros(3)])[None, :]
        self._update(np.array([d - pred]), H, np.array([[sigma**2]]))

    def sideways_std(self) -> float:
        """sqrt(trace) of the position covariance projected on the plane perpendicular to the estimated LOS."""
        ell = self.x[:3] / np.linalg.norm(self.x[:3])
        Pi = np.eye(3) - np.outer(ell, ell)
        return float(np.sqrt(max(np.trace(Pi @ self.P[:3, :3] @ Pi), 0.0)))


def _perp_basis(ell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    helper = np.array([0.0, 0.0, 1.0]) if abs(ell[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    n1 = np.cross(ell, helper)
    n1 /= np.linalg.norm(n1)
    return n1, np.cross(ell, n1)


def simulate(method: str, a_leader: float, t_hidden: float, seed: int, p: ExploreParams = ExploreParams(),
             noise: bool = True) -> dict:
    """One run. Returns time series and summary metrics (errors in m)."""
    if method not in METHODS:
        raise ValueError(method)
    rng = np.random.default_rng(seed)
    t_end = p.t_first_visible + p.n_gaps * (t_hidden + p.t_visible)
    n = int(round(t_end / p.dt))
    a_lead = leader_acceleration(rng, a_leader, n, p.dt)
    bias_dir = rng.normal(size=3)
    bias = (p.imu_bias if noise else 0.0) * bias_dir / np.linalg.norm(bias_dir)
    cam_every = max(1, int(round(1 / (p.cam_rate * p.dt))))
    uwb_every = max(1, int(round(1 / (p.uwb_rate * p.dt))))
    r_star = np.array([p.x_star, 0.0, 0.0])

    r, v = r_star.copy(), np.zeros(3)
    kf = RelativeKF(dt=p.dt, q=max(a_leader, p.q_floor) ** 2)
    kf.x = np.concatenate([r, v])
    use_range = method not in ("frozen", "predict")
    use_dir = method.startswith("predict_range_dir")
    # separate random stream for the direction sensor so the other methods keep identical noise (paired seeds)
    rng_dir = np.random.default_rng(seed + 10_000_000)
    sig_axis = np.deg2rad(p.aoa_sigma_deg) / np.sqrt(2.0)        # per perpendicular axis
    bias_ang = np.zeros(2)
    if method == "predict_range_dir_bias":
        phi = rng_dir.uniform(0, 2 * np.pi)
        bias_ang = np.deg2rad(p.aoa_bias_deg) * np.array([np.cos(phi), np.sin(phi)])
    probing, t_p0, n1, n2 = False, 0.0, np.zeros(3), np.zeros(3)
    w, rho = p.probe_omega, p.probe_rho

    est_err = np.zeros(n)
    side_err = np.zeros(n)
    form_err = np.zeros(n)
    vis_log = np.zeros(n, dtype=bool)
    probe_log = np.zeros(n, dtype=bool)

    # Linearised KF during gaps (E21): the range is linearised around a nominal relative trajectory that starts at
    # the estimate and then moves only with the follower's KNOWN acceleration (so probing moves it sideways, which
    # is the information probing adds). The nominal is re-centred on the estimate every p_relin seconds.
    relin_every = int(round(1.0 / p.dt))
    r_lin = v_lin = None
    k_relin = 0
    for k in range(n):
        t = k * p.dt
        vis = visible(t, p, t_hidden)
        if vis:
            r_lin = v_lin = None
        elif r_lin is None or k - k_relin >= relin_every:
            r_lin, v_lin, k_relin = kf.x[:3].copy(), kf.x[3:].copy(), k
        # measurements
        if vis and k % cam_every == 0:
            kf.update_position(r + (rng.normal(0, p.cam_sigma, 3) if noise else 0.0), p.cam_sigma)
        if use_range and k % uwb_every == 0:
            d_meas = np.linalg.norm(r) + (rng.normal(0, p.uwb_sigma) if noise else 0.0)
            if vis or method == "predict_range":
                kf.update_range_los(d_meas, p.uwb_sigma)          # part A: along the line of sight only
            elif use_dir:
                # D44: range + direction -> relative position measurement. True direction rotated by small
                # angles (noise + optional unknown bias) about two axes perpendicular to the line of sight.
                ell_t = r / np.linalg.norm(r)
                m1, m2 = _perp_basis(ell_t)
                ang = (rng_dir.normal(0.0, sig_axis, 2) if noise else np.zeros(2)) + bias_ang
                u = ell_t + np.tan(ang[0]) * m1 + np.tan(ang[1]) * m2
                u /= np.linalg.norm(u)
                ell_e = kf.x[:3] / np.linalg.norm(kf.x[:3])
                L = np.outer(ell_e, ell_e)
                R_dir = p.uwb_sigma**2 * L + (d_meas * sig_axis) ** 2 * (np.eye(3) - L)   # filter assumes no bias
                kf.update_position(d_meas * u, R=R_dir)
            else:
                kf.update_range(d_meas, p.uwb_sigma, r_nom=r_lin)  # part C: full update, probing adds sideways info
        # probing logic [Ours, exploratory]
        if vis:
            probing = False
        elif method == "predict_range_probe" and not probing and kf.sideways_std() > p.probe_trigger:
            probing, t_p0 = True, t
            n1, n2 = _perp_basis(kf.x[:3] / np.linalg.norm(kf.x[:3]))
        if probing:
            ph = w * (t - t_p0)
            # offset starts at 0: delta = rho*((cos-1) n1 + sin n2)
            delta = rho * ((np.cos(ph) - 1.0) * n1 + np.sin(ph) * n2)
            ddelta = rho * w * (-np.sin(ph) * n1 + np.cos(ph) * n2)
            dddelta = -rho * w**2 * (np.cos(ph) * n1 + np.sin(ph) * n2)
        else:
            delta = ddelta = dddelta = np.zeros(3)
        # formation control on the estimate: e = r - r_ref, e_ddot = a_leader - a_follower - delta_ddot
        e_hat = kf.x[:3] - (r_star + delta)
        edot_hat = kf.x[3:] - ddelta
        a_f = p.kp * e_hat + p.kd * edot_hat - dddelta
        na = np.linalg.norm(a_f)
        if na > p.a_max:
            a_f *= p.a_max / na
        # truth (exact for piecewise-constant acceleration)
        acc = a_lead[k] - a_f
        r = r + v * p.dt + 0.5 * acc * p.dt**2
        v = v + acc * p.dt
        # estimator propagation
        if not (method == "frozen" and not vis):
            kf.predict(a_f + bias)
        if r_lin is not None:
            r_lin = r_lin + v_lin * p.dt - 0.5 * (a_f + bias) * p.dt**2
            v_lin = v_lin - (a_f + bias) * p.dt
        # log
        err = kf.x[:3] - r
        ell = r / np.linalg.norm(r)
        est_err[k] = np.linalg.norm(err)
        side_err[k] = np.linalg.norm(err - (err @ ell) * ell)
        form_err[k] = np.linalg.norm(r - r_star)
        vis_log[k] = vis
        probe_log[k] = probing

    after = np.arange(n) * p.dt >= p.t_first_visible
    hidden = after & ~vis_log
    return {
        "est_err": est_err, "side_err": side_err, "form_err": form_err, "visible": vis_log, "probing": probe_log,
        "max_est_err_hidden": float(est_err[hidden].max()) if hidden.any() else 0.0,
        "max_side_err_hidden": float(side_err[hidden].max()) if hidden.any() else 0.0,
        "max_form_err": float(form_err[after].max()),
        "rms_form_err": float(np.sqrt(np.mean(form_err[after] ** 2))),
        "probe_fraction_hidden": float(probe_log[hidden].mean()) if hidden.any() else 0.0,
    }
