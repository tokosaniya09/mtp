"""Tests for the noisy camera of the camera-noise check (src/vsfc/camera_noise.py; maths note 7, T-N1..T-N6), the
Kalman baseline's position-only camera mode, and the closed loop with a noisy camera (sim/phase2.py)."""

import numpy as np
import pytest
from scipy.linalg import solve_continuous_are
from scipy.spatial.transform import Rotation

from vsfc.camera_noise import NoisyCamera
from vsfc.config import load_case_study
from vsfc.controllers.cascade import CascadeController
from vsfc.controllers.thrust_mapping import ReferenceGenerator
from vsfc.hidden_estimator import TwoStageHiddenEstimator, switch_time
from vsfc.kalman_baseline import KalmanBaselineEstimator
from vsfc.observer import AdaptiveVelocityObserver
from vsfc.sim.cascade import CascadeSystem
from vsfc.sim.inner_loop import lqr_reference_inner
from vsfc.sim.leaders import ManoeuvringLeader
from vsfc.sim.phase2 import simulate_phase2
from vsfc.sim.visibility import GapSchedule
from vsfc.switched_estimator import SwitchedEstimator
from vsfc.uwb import UWBSensor

X_STAR, S_STAR = 4.0, np.array([1.0, 0.25, 0.25])          # follower 2 of the case study: Delta = (4, 1, 1) m
H = 1e-3


def _cam(sigma_px=0.5, rate_hz=30.0, tau_d=0.2, seed=0):
    return NoisyCamera(X_STAR, S_STAR, sigma_px=sigma_px, rate_hz=rate_hz, tau_d=tau_d, h=H, focal=3.2e-3,
                       pitch=3.0e-6, sphere_radius=0.1, seed=seed)


def test_sigmas_formula():
    # (N7.1) at the formation distance: f_px = 1067 px, rho = 25 px at 4.24 m
    cam = _cam()
    s_x, s_lat = cam.sigmas(4.24)
    assert cam.f_px == pytest.approx(3.2e-3 / 3.0e-6, rel=1e-12)
    assert s_lat == pytest.approx(0.002, abs=1e-4)                          # 2.0 mm (note 7 §2)
    assert s_x == pytest.approx(0.084, abs=1e-3)                            # 8.4 cm
    assert s_x / s_lat == pytest.approx(4.24 / 0.1, rel=1e-12)              # depth / lateral = x / R_s


@pytest.mark.parametrize("angles", [(0.0, 0.0, 0.0), (10.0, -8.0, 30.0)])
def test_noise_std_and_frame(angles):
    # T-N1 / T-N4: per-axis std in the camera frame matches (N7.1) within 3 %; the depth noise lies along the
    # optical axis R_j e1; R_c is the covariance of the frame in the virtual frame
    R_j = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    e_true = np.zeros(3)
    r_v = X_STAR * (e_true + S_STAR)
    c_true = R_j.T @ r_v
    cam = _cam(seed=3)
    n = 20000
    errs = np.empty((n, 3))
    for k in range(n):
        cam.start(e_true, R_j, np.zeros(3))
        errs[k] = R_j.T @ (cam.r_m - r_v)
    s_x, s_lat = cam.sigmas(c_true[0])
    np.testing.assert_allclose(errs.std(axis=0), [s_x, s_lat, s_lat], rtol=0.03)
    np.testing.assert_allclose(errs.mean(axis=0), 0.0, atol=4 * s_x / np.sqrt(n))
    cov_v = np.cov((errs @ R_j.T).T)
    R_c = cam.covariance(r_v, R_j)
    np.testing.assert_allclose(cov_v, R_c, atol=0.05 * s_x ** 2)
    np.testing.assert_allclose(cam.e_m, cam.r_m / X_STAR - S_STAR, atol=1e-15)


def test_frames_held_between_samples():
    # T-N3: a new frame every `every` steps (33 at 30 Hz, h = 1 ms), the last one held in between
    cam = _cam()
    assert cam.every == 33 and cam.dt == pytest.approx(0.033)
    R_j = np.eye(3)
    cam.start(np.zeros(3), R_j, np.zeros(3))
    flags, held = [], []
    for _ in range(99):
        before = cam.e_m.copy()
        new = cam.step(np.zeros(3), R_j)
        flags.append(new)
        held.append(new or np.array_equal(cam.e_m, before))
    assert all(held)
    assert [k for k, f in enumerate(flags) if f] == [32, 65, 98]


def test_differentiator_noise_gain_and_ramp():
    # T-N5: e_dot noise std = (1 - a)/dt * sqrt(2 / (1 + a)) * sigma_e (white input through the dirty derivative,
    # sum of the squared impulse response = 2 / (1 + a)); a noise-free ramp gives its slope after the transient
    tau = 0.2
    cam = _cam(tau_d=tau, seed=5)
    R_j = np.eye(3)
    cam.start(np.zeros(3), R_j, np.zeros(3))
    out = []
    for _ in range(33 * 6000):
        if cam.step(np.zeros(3), R_j):
            out.append(cam.e_dot_m.copy())
    out = np.array(out[200:])
    s_x, s_lat = cam.sigmas(X_STAR)
    a = tau / (tau + cam.dt)
    gain = (1 - a) / cam.dt * np.sqrt(2 / (1 + a))
    np.testing.assert_allclose(out.std(axis=0), gain * np.array([s_x, s_lat, s_lat]) / X_STAR, rtol=0.05)
    clean = _cam(sigma_px=0.0, tau_d=tau)
    slope = np.array([0.02, -0.01, 0.005])                      # 1/s, feature-error rate
    clean.start(np.zeros(3), R_j, np.zeros(3))
    for k in range(1, 33 * 200 + 1):
        clean.step(slope * k * H, R_j)
    np.testing.assert_allclose(clean.e_dot_m, slope, rtol=1e-6)
    np.testing.assert_allclose(clean.e_m, slope * 33 * 200 * H, atol=1e-12)    # sigma 0: frames exact


def test_start_uses_velocity_guess_and_rejects_behind():
    cam = _cam(sigma_px=0.0)
    guess = np.array([0.1, -0.2, 0.05])
    cam.start(np.zeros(3), np.eye(3), guess)
    np.testing.assert_array_equal(cam.e_dot_m, guess)
    with pytest.raises(ValueError):
        cam.start(-S_STAR - np.array([0.5, 0.0, 0.0]), np.eye(3), np.zeros(3))   # depth x <= 0
    with pytest.raises(ValueError):
        _cam(sigma_px=-1.0)


# ---- Kalman baseline, position-only camera (note 7 §4, T-N6) -----------------------------------------------------

@pytest.fixture(scope="module")
def case():
    return load_case_study()


@pytest.fixture(scope="module")
def fol(case):
    return next(f for f in case.followers if f.id == 2)


def _kf(case, fol, model="ca", cam_mode="pos", q=0.013):
    return KalmanBaselineEstimator(AdaptiveVelocityObserver.from_config(fol, case.g), fol.s_star, fol.x_star,
                                   fol.mass, case.g, model=model, q=q, sigma_d=0.1, sigma_theta=np.deg2rad(5.0),
                                   h=H, cam_mode=cam_mode)


def _static_kf_estimate(case, fol, use_prediction: bool, n=4000):
    est = _kf(case, fol)
    cam = NoisyCamera(fol.x_star, fol.s_star, 0.5, 30.0, 0.2, H, fol.focal_length, seed=7)
    e_true = np.array([0.02, -0.01, 0.03])
    z = est.begin_step(0.0, True, np.zeros(16), e_true, np.zeros(3))
    for _ in range(n):
        cam.start(e_true, np.eye(3), np.zeros(3))
        cov = (lambda r: cam.covariance(r, np.eye(3))) if use_prediction else cam.R_c
        z = est.camera_frame(z, cam.r_m, cov)
    return z, est, cam, fol.x_star * (e_true + fol.s_star)


def test_kf_position_only_unbiased_on_static_target(case, fol):
    # T-N6: frames of a fixed relative position, no prediction step in between: with the covariance evaluated at the
    # KF's prediction the mean converges to the true position; at the measurement it is biased low in depth (E39)
    z, est, cam, r_true = _static_kf_estimate(case, fol, use_prediction=True)
    s_x, _ = cam.sigmas(r_true[0])
    np.testing.assert_allclose(z[7:10], r_true, atol=4 * s_x / np.sqrt(4000))
    assert np.all(np.linalg.eigvalsh(est.P) > 0)
    z_bad, *_ = _static_kf_estimate(case, fol, use_prediction=False)
    assert z_bad[7] < r_true[0] - 4 * s_x / np.sqrt(4000)


def test_kf_camera_frame_noop_in_pos_vel_mode(case, fol):
    est = _kf(case, fol, cam_mode="pos_vel")
    z = est.begin_step(0.0, True, np.zeros(16), np.zeros(3), np.zeros(3))
    np.testing.assert_array_equal(est.camera_frame(z, np.ones(3), np.eye(3)), z)
    with pytest.raises(ValueError):
        _kf(case, fol, cam_mode="vel")


# ---- closed loop with a noisy camera ----------------------------------------------------------------------------

def _controller(case, fol, h):
    A = np.zeros((6, 6)); A[:3, 3:] = np.eye(3) / fol.x_star
    B = np.zeros((6, 3)); B[3:] = np.eye(3) / fol.mass
    Ko = np.linalg.solve(fol.R, B.T @ solve_continuous_are(A, B, fol.Q, fol.R))
    _, Ki = lqr_reference_inner(fol)
    return CascadeController(lambda d: -fol.beta * np.tanh(Ko @ d / fol.beta),
                             lambda xe: -fol.gamma * np.tanh(Ki @ xe / fol.gamma),
                             ReferenceGenerator.from_case_study(case, fol, dt=h))


def _ours(case, fol):
    hid = TwoStageHiddenEstimator(fol.x_star, fol.s_star, fol.mass, case.g, omega=1.5,
                                  tau_c=switch_time(1.5, 0.2, 0.47))
    return SwitchedEstimator(AdaptiveVelocityObserver.from_config(fol, case.g), hid, fol.s_star)


class _CountingKF(KalmanBaselineEstimator):
    frames = 0

    def camera_frame(self, z, r_m, R_c):
        self.frames += 1
        return super().camera_frame(z, r_m, R_c)


def test_closed_loop_gap_run_with_noisy_camera(case, fol):
    # visible 5 s, hidden 4 s, visible 2 s: finite and bounded; the KF gets one update per frame (30.3 Hz while
    # visible); the noisy camera changes the run (not the exact path), and the metrics keep the true e
    h, T = 1e-3, 11.0
    leader = ManoeuvringLeader.random([2.5, -1.0, 0.0], [0.4, 0.5, 0.4], 0.2, seed=11)
    sysm = CascadeSystem.from_case_study(case, fol, leader=leader)
    x0 = sysm.initial_state(np.zeros(3), np.zeros(3), np.zeros(3))
    runs = {}
    kf = _CountingKF(AdaptiveVelocityObserver.from_config(fol, case.g), fol.s_star, fol.x_star, fol.mass, case.g,
                     model="ca", q=0.013, sigma_d=0.1, sigma_theta=np.deg2rad(5.0), h=h, cam_mode="pos")
    for name, est, noisy in (("exact", _ours(case, fol), False), ("ours", _ours(case, fol), True), ("kf", kf, True)):
        uwb = UWBSensor(range_sigma=0.1, dir_sigma=np.deg2rad(5.0), bias=np.deg2rad([0.0, 0.0, 5.0]), seed=1)
        cam = NoisyCamera(fol.x_star, fol.s_star, 0.5, 30.0, 0.2, h, fol.focal_length, seed=4) if noisy else None
        runs[name] = simulate_phase2(sysm, _controller(case, fol, h), est, GapSchedule(5.0, 4.0, 2.0, 1), uwb, x0, T,
                                     h, camera=cam)
    for name, tr in runs.items():
        gap = ~tr.visible
        print(f"{name}: est max hidden {tr.est_pos_error[gap].max():.3f} m, form max {tr.formation_error.max():.3f} m")
        assert np.all(np.isfinite(tr.e)) and np.all(np.isfinite(tr.v_hat))
        assert tr.est_pos_error[gap].max() < 0.8
        assert tr.formation_error.max() < 1.0
    assert not np.array_equal(runs["ours"].mu, runs["exact"].mu)
    visible_steps = int(runs["kf"].visible.sum())
    assert abs(kf.frames - visible_steps / 33) <= 3                     # one update per frame, 2 starts


# ---- maths note 8: camera velocity filter (vel_mode 'kf'), T-N8.1..T-N8.4 ----
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov  # noqa: E402

from vsfc.dynamics import E3                                      # noqa: E402

MASS, G = 1.2, 9.81


def _cam_kf(sigma_px=0.5, seed=0, q=0.013):
    return NoisyCamera(X_STAR, S_STAR, sigma_px=sigma_px, rate_hz=30.0, tau_d=0.2, h=H, focal=3.2e-3, pitch=3.0e-6,
                       sphere_radius=0.1, seed=seed, vel_mode="kf", q_jerk=q, mass=MASS, g=G)


def _ss_vel_std(dt, q, sigma, noise_only=False):
    """Steady-state velocity std of the per-axis 'ca' filter (note 8 §4): posterior (Riccati) std, or with
    noise_only the spread of the estimate caused by the measurement noise alone."""
    F = np.array([[1, dt, dt * dt / 2], [0, 1, dt], [0, 0, 1]])
    Q = q * np.array([[dt ** 5 / 20, dt ** 4 / 8, dt ** 3 / 6], [dt ** 4 / 8, dt ** 3 / 3, dt ** 2 / 2],
                      [dt ** 3 / 6, dt ** 2 / 2, dt]])
    Hm = np.array([[1.0, 0.0, 0.0]])
    P = solve_discrete_are(F.T, Hm.T, Q, np.array([[sigma ** 2]]))
    K = P @ Hm.T / (Hm @ P @ Hm.T + sigma ** 2)
    if not noise_only:
        return float(np.sqrt(((np.eye(3) - K @ Hm) @ P)[1, 1]))
    # static target: the estimate moves only with the measurement noise; steady-state filter
    # x+ = (I - K H) F x+ + K y  ->  Sigma = A Sigma A^T + sigma^2 K K^T
    A = (np.eye(3) - K @ Hm) @ F
    return float(np.sqrt(solve_discrete_lyapunov(A, sigma ** 2 * K @ K.T)[1, 1]))


def _thrust_for(minus_a_follower):
    """Thrust vector (N) that gives u = -g e3 + T / m = minus_a_follower."""
    return MASS * (np.asarray(minus_a_follower, float) + G * E3)


def test_kf_needs_mass_and_mode_check():
    with pytest.raises(ValueError):
        NoisyCamera(X_STAR, S_STAR, 0.5, 30.0, 0.2, H, 3.2e-3, vel_mode="kf")
    with pytest.raises(ValueError):
        NoisyCamera(X_STAR, S_STAR, 0.5, 30.0, 0.2, H, 3.2e-3, vel_mode="bad")


def test_kf_static_velocity_noise():
    # T-N8.1: static target, R_j = I (depth along x): the velocity estimate's spread per axis matches the
    # noise-only steady-state value (note 8 §4) within 15 %, is below the Riccati bound, and is far below the (N7.2)
    # differentiator's depth noise
    cam = _cam_kf(seed=5)
    e_true, R_j = np.zeros(3), np.eye(3)
    cam.start(e_true, R_j, np.zeros(3))
    T0 = _thrust_for(np.zeros(3))
    v = []
    for k in range(1, 150_000):
        if cam.step(e_true, R_j, T0) and k * H > 5.0:
            v.append(X_STAR * cam.e_dot_m)
    v = np.array(v)
    s_x, s_lat = cam.sigmas(X_STAR * S_STAR[0])
    expected = [_ss_vel_std(cam.dt, 0.013, s, noise_only=True) for s in (s_x, s_lat, s_lat)]
    np.testing.assert_allclose(v.std(axis=0), expected, rtol=0.15)
    assert np.all(v.std(axis=0) < [_ss_vel_std(cam.dt, 0.013, s) for s in (s_x, s_lat, s_lat)])
    np.testing.assert_allclose(v.mean(axis=0), 0.0, atol=0.02)
    assert v.std(axis=0)[0] < 0.3 * 4.45 * s_x                    # differentiator gain 4.45 /s at tau_d 0.2 (§3)


def test_kf_constant_velocity_unbiased():
    # T-N8.2: constant relative velocity, follower not accelerating: tracked without bias
    cam = _cam_kf(seed=6)
    R_j = np.eye(3)
    r0, vel = X_STAR * S_STAR, np.array([0.3, -0.2, 0.1])
    e_of = lambda t: (r0 + vel * t) / X_STAR - S_STAR
    cam.start(e_of(0.0), R_j, np.zeros(3))
    T0 = _thrust_for(np.zeros(3))
    err = []
    for k in range(1, 20_000):
        cam.step(e_of(k * H), R_j, T0)
        if k * H > 5.0:
            err.append(X_STAR * cam.e_dot_m - vel)
    np.testing.assert_allclose(np.mean(err, axis=0), 0.0, atol=0.02)


def test_kf_follower_acceleration_no_lag():
    # T-N8.3: leader at rest, follower accelerating (known through the thrust, IMU): relative velocity tracked
    # without lag; without the thrust input the error is much larger
    A, w = np.array([0.5, 0.3, 0.2]), np.array([1.0, 2.0, 0.5])
    a_f = lambda t: A * np.sin(w * t)
    v_f = lambda t: -A / w * np.cos(w * t)                         # zero-mean: the follower does not drift
    p_f = lambda t: -A / w ** 2 * np.sin(w * t)
    r0, R_j = X_STAR * S_STAR, np.eye(3)
    e_of = lambda t: (r0 - p_f(t)) / X_STAR - S_STAR
    out = {}
    for use_u in (True, False):
        cam = _cam_kf(seed=7)
        cam.start(e_of(0.0), R_j, -v_f(0.0) / X_STAR)
        err = []
        for k in range(1, 20_000):
            thrust = _thrust_for(-a_f((k - 1) * H)) if use_u else None   # u = -a_follower, held over the step
            cam.step(e_of(k * H), R_j, thrust)
            if k * H > 3.0:
                err.append(X_STAR * cam.e_dot_m - (-v_f(k * H)))
        out[use_u] = np.sqrt(np.mean(np.square(err)))
    assert out[True] < 0.06
    assert out[False] > 2.0 * out[True]


def test_diff_mode_ignores_thrust():
    # T-N8.4: 'diff' mode is unchanged by the new thrust argument (run 3 reproducible)
    a, b = _cam(seed=9), _cam(seed=9)
    R_j = np.eye(3)
    e_of = lambda t: np.array([0.01 * t, 0.0, -0.005 * t])
    a.start(e_of(0.0), R_j, np.zeros(3))
    b.start(e_of(0.0), R_j, np.zeros(3))
    for k in range(1, 3000):
        a.step(e_of(k * H), R_j)
        b.step(e_of(k * H), R_j, np.array([1.0, 2.0, 3.0]))
        assert np.array_equal(a.e_m, b.e_m) and np.array_equal(a.e_dot_m, b.e_dot_m)


def test_switch_time_start_error_rule():
    # (N8.4): zero start errors give the jerk rule; larger start errors give an earlier switch; the drift at the
    # switch equals the noise floor N_3
    from vsfc.hidden_estimator import switch_time_jerk, switch_time_start_error, third_order_noise_rms
    args = (1.5, 1.0, 0.2, 0.1, 0.02)
    assert switch_time_start_error(*args, 0.0, 0.0) == pytest.approx(switch_time_jerk(*args), rel=1e-6)
    t1 = switch_time_start_error(*args, 0.05, 0.1)
    t2 = switch_time_start_error(*args, 0.1, 0.2)
    assert t2 < t1 < switch_time_jerk(*args)
    N3 = third_order_noise_rms(*args[:2], *args[3:])[0]
    assert 0.05 * t1 + 0.1 * t1 ** 2 / 2 + 0.2 * t1 ** 3 / 6 == pytest.approx(N3, rel=1e-6)


def test_steady_state_std_matches_riccati():
    # note 8 §4/§7: the camera's steady-state depth-axis stds equal the per-axis Riccati value
    cam = _cam_kf()
    s_v, _ = cam.steady_state_std(4.24)
    assert s_v == pytest.approx(_ss_vel_std(cam.dt, 0.013, cam.sigmas(4.24)[0]), rel=1e-9)
    assert s_v == pytest.approx(0.071, abs=0.002)


def test_camera_handover_slots():
    # note 8 §7: camera_handover writes v_hat (and a_hat with C1), nothing else
    from vsfc.acceleration_filter import AccelerationFilter
    from vsfc.hidden_estimator import AccelHiddenEstimator
    obs = AdaptiveVelocityObserver.from_config(load_case_study().followers[0], 9.81) \
        if hasattr(load_case_study(), "followers") else None
    if obs is None:
        pytest.skip("observer config layout")
    hid = AccelHiddenEstimator(X_STAR, S_STAR, MASS, G, omega=1.5, omega_a=1.0, lam=0.2, tau_c=1.0)
    est = SwitchedEstimator(obs, hid, S_STAR, accel_filter=AccelerationFilter(X_STAR, MASS, G, omega_v=2.0))
    z = np.arange(13, dtype=float)
    out = est.camera_handover(z, np.array([0.1, 0.2, 0.3]), np.array([-1.0, -2.0, -3.0]))
    np.testing.assert_array_equal(out[3:6], [0.1, 0.2, 0.3])
    np.testing.assert_array_equal(out[7:10], [-1.0, -2.0, -3.0])
    keep = np.r_[0:3, 6, 10:13]
    np.testing.assert_array_equal(out[keep], z[keep])
