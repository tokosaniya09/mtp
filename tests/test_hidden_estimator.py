"""Tests for the two-stage hidden estimator (src/vsfc/hidden_estimator.py), note 2 §3 (N2.2)-(N2.8)."""

import numpy as np
import pytest

from vsfc.dynamics import E3
from scipy import integrate

from vsfc.hidden_estimator import (NOISE_BANDWIDTH, TwoStageHiddenEstimator, ball_bounds, noise_floor_rms,
                                   switch_time, switch_time_typical)
from vsfc.observer import pack_observer_state
from vsfc.sim.integrators import rk4_step

X_STAR, S_STAR, M, G = 4.0, np.array([1.0, 0.25, 0.25]), 1.3, 9.81     # follower 2: s* = Delta / x*


def _run(est, a_leader, follower_acc, w, T, h=1e-3):
    """True relative motion (eq. (5)) and the estimator from an exact start; returns times, r_tilde, v_tilde.
    a_leader(t) (3,); follower_acc(t) (3,) = dv_j/dt, held over each step like the thrust (ZOH); the thrust vector
    is m (g e3 - dv_j/dt) by eq. (1). The measurement is continuous here (z = r + w inside the step) so that the
    test checks the equations exactly; sampling lag is a separate, simulation-level effect."""
    r, v = X_STAR * S_STAR.copy(), np.array([0.3, -0.2, 0.1])
    z = pack_observer_state(r / X_STAR - S_STAR, v, 0.7)
    n = int(round(T / h)); out_r, out_v = [], []
    for k in range(n):
        t = k * h
        acc_j = follower_acc(t)
        thrust = M * (G * E3 - acc_j)
        def f(tt, xx):
            rr, vv, zz = xx[:3], xx[3:6], xx[6:]
            return np.concatenate([vv, a_leader(tt) - acc_j, est.derivatives(zz, tt, thrust, rr + w(tt))])
        x = rk4_step(f, t, np.concatenate([r, v, z]), h)
        r, v, z = x[:3], x[3:6], x[6:]
        out_r.append(r - X_STAR * (z[:3] + S_STAR)); out_v.append(v - z[3:6])
    return h * np.arange(1, n + 1), np.array(out_r), np.array(out_v), z


def test_bounds_and_switch_time_match_note_2():
    Br, Bv = ball_bounds(omega=2.0, zeta=1.0, w_bar=1.15)
    assert Br == pytest.approx(0.25 + 1.2707 * 1.15)
    assert Bv == pytest.approx(2.0 * 1.0 / 2.0 + 0.7358 * 2.0 * 1.15)                # E30
    assert switch_time(2.0, 1.0, 1.15) == pytest.approx(np.sqrt(2 * Br), rel=1e-12)
    assert switch_time(2.0, 0.0, 1.15) == float("inf")


def test_velocity_gains_from_the_error_equations_e30():
    # error dynamics of (N2.4): r_dot = -L1 r + v - L1 w, v_dot = -L2 r + a - L2 w. Integrate the impulse responses
    # of a -> v and w -> v and compare their absolute integrals with GAIN_A_TO_V / w and GAIN_W_TO_V * w
    from scipy.linalg import expm
    from vsfc.hidden_estimator import GAIN_A_TO_V, GAIN_W_TO_V
    for w in (0.5, 1.0, 1.5, 3.0):
        A = np.array([[-2 * w, 1.0], [-w * w, 0.0]])
        t = np.linspace(0.0, 60.0 / w, 60001)
        Phi = np.array([expm(A * tt) for tt in t])
        h_a = Phi[:, 1, 1]                                  # input a enters v_dot: column [0, 1]
        h_w = Phi @ np.array([-2 * w, -w * w])              # input w: column [-L1, -L2]
        assert integrate.trapezoid(np.abs(h_a), t) == pytest.approx(GAIN_A_TO_V / w, rel=1e-3)
        assert integrate.trapezoid(np.abs(h_w[:, 1]), t) == pytest.approx(GAIN_W_TO_V * w, rel=1e-3)
        assert np.all(h_a >= -1e-12) and np.all(h_a <= 1.0 + 1e-12)   # M2 for velocity: kernel <= prediction's 1


def test_stage_one_is_exact_for_constant_velocity_leader():
    # (N2.2) with a_i = 0: the error equations are r_tilde_dot = v_tilde, v_tilde_dot = 0, so from an exact start the
    # estimate stays exact even though the follower accelerates
    est = TwoStageHiddenEstimator(X_STAR, S_STAR, M, G, omega=2.0, tau_c=np.inf)
    acc = lambda t: np.array([0.5 * np.sin(t), -0.3, 0.2 * np.cos(2 * t)])
    _, rt, vt, z = _run(est, lambda t: np.zeros(3), acc, lambda t: np.zeros(3), T=5.0)
    assert np.abs(rt).max() < 1e-9 and np.abs(vt).max() < 1e-9
    assert z[6] == 0.7                                                    # zeta_hat frozen


def test_worked_example_2_of_note_2():
    # leader pushes sideways at 1 m/s^2 the whole time; every reading is off by +1.15 m sideways; omega = 2
    tau_c = switch_time(2.0, 1.0, 1.15)
    est = TwoStageHiddenEstimator(X_STAR, S_STAR, M, G, omega=2.0, tau_c=tau_c)
    for sign, settle in ((+1, 0.90), (-1, 1.40)):
        t, rt, _, _ = _run(est, lambda t: np.array([0.0, 1.0, 0.0]), lambda t: np.zeros(3),
                           lambda t: np.array([0.0, sign * 1.15, 0.0]), T=10.0)
        k_c = int(round(tau_c / 1e-3)) - 1
        assert abs(rt[k_c, 1]) == pytest.approx(0.5 * tau_c ** 2, rel=2e-3)     # prediction drift at the switch
        assert abs(rt[-1, 1]) == pytest.approx(settle, abs=0.01)                 # settles at 1.15 -/+ 0.25
        assert np.abs(rt[:, [0, 2]]).max() < 1e-9                               # other axes untouched


def test_no_measurement_yet_means_prediction():
    est = TwoStageHiddenEstimator(X_STAR, S_STAR, M, G, omega=2.0, tau_c=0.0)
    z = pack_observer_state(np.zeros(3), np.ones(3), 0.0)
    thrust = M * G * E3
    np.testing.assert_allclose(est.derivatives(z, 5.0, thrust, None),
                               np.concatenate([np.ones(3) / X_STAR, np.zeros(3), [0.0]]), atol=1e-12)


def test_noise_bandwidth_is_five_quarters_omega():
    # (N2.7): integral of h^2 for h(t) = (2 w - w^2 t) e^(-w t), impulse response of (2 w s + w^2)/(s + w)^2
    for w in (0.5, 1.0, 2.0, 3.0):
        val = integrate.quad(lambda t: ((2 * w - w * w * t) * np.exp(-w * t)) ** 2, 0.0, 80.0 / w)[0]
        assert val / w == pytest.approx(NOISE_BANDWIDTH, rel=1e-9)


def test_noise_floor_matches_estimator_with_held_noise():
    # stage 2 from t = 0, leader not accelerating, per-axis white noise sampled at 20 Hz and held (as UWBSensor)
    rng = np.random.default_rng(3)
    sigma, Ts, T, h = 0.26, 0.05, 300.0, 5e-3
    noise = rng.normal(0.0, sigma, (int(T / Ts) + 2, 3))
    est = TwoStageHiddenEstimator(X_STAR, S_STAR, M, G, omega=1.0, tau_c=0.0)
    t, rt, _, _ = _run(est, lambda t: np.zeros(3), lambda t: np.zeros(3), lambda t: noise[int(t / Ts + 1e-9)], T, h)
    rms = rt[t > 20.0].std(axis=0)
    np.testing.assert_allclose(rms, noise_floor_rms(1.0, sigma, Ts), rtol=0.1)


def test_stage_two_acceleration_response_never_exceeds_prediction_drift():
    # note 2 §3.4: kernel t e^(-w t) <= t, so from an exact start |r_tilde| <= zeta t^2 / 2 for any |a_i| <= zeta
    zeta = 0.2
    rng = np.random.default_rng(0)
    signs = rng.choice([-1.0, 1.0], (40, 3))
    for a in (lambda t: zeta * np.array([0.0, 1.0, 0.0]), lambda t: zeta * signs[min(int(t / 0.25), 39)]):
        est = TwoStageHiddenEstimator(X_STAR, S_STAR, M, G, omega=1.0, tau_c=0.0)
        t, rt, _, _ = _run(est, a, lambda t: np.zeros(3), lambda t: np.zeros(3), T=10.0, h=2e-3)
        assert np.all(np.abs(rt) <= 0.5 * zeta * t[:, None] ** 2 + 1e-9)


def test_typical_switch_time_d55():
    # (N2.8) with the scenario values: |Delta| = sqrt(18) m, 5 deg direction noise -> per-axis 0.262 m; 20 Hz; omega 1
    sigma_w = np.sqrt(18.0) * np.deg2rad(5.0) / np.sqrt(2.0)
    N = noise_floor_rms(1.0, sigma_w, 0.05)
    assert N == pytest.approx(sigma_w * np.sqrt(1.25 * 0.05))
    tau = switch_time_typical(1.0, 0.2, sigma_w, 0.05)
    assert tau == pytest.approx(np.sqrt(2 * N / 0.2)) and 0.80 < tau < 0.82
    assert tau < switch_time(1.0, 0.2, np.sqrt(18.0) * np.deg2rad(5.0) + 0.1)
    assert switch_time_typical(1.0, 0.0, sigma_w, 0.05) == float("inf")


# ---- option C1 (D63): AccelHiddenEstimator, maths note 4 (N4.2)-(N4.3) ------------------------------------------

from vsfc.hidden_estimator import (AccelHiddenEstimator, switch_time_jerk, third_order_gains,  # noqa: E402
                                   third_order_noise_rms)


def _run_acc(est, a_leader, follower_acc, w, T, h=1e-3, a_hat0=None):
    """As _run, for the 10-state estimator; a_hat starts at a_leader(0) (exact) unless a_hat0 is given."""
    r, v = X_STAR * S_STAR.copy(), np.array([0.3, -0.2, 0.1])
    a0 = a_leader(0.0) if a_hat0 is None else np.asarray(a_hat0, float)
    z = np.concatenate([pack_observer_state(r / X_STAR - S_STAR, v, 0.7), a0])
    n = int(round(T / h)); out_r, out_v, out_a = [], [], []
    for k in range(n):
        t = k * h
        acc_j = follower_acc(t)
        thrust = M * (G * E3 - acc_j)

        def f(tt, xx):
            rr, vv, zz = xx[:3], xx[3:6], xx[6:]
            return np.concatenate([vv, a_leader(tt) - acc_j, est.derivatives(zz, tt, thrust, rr + w(tt))])
        x = rk4_step(f, t, np.concatenate([r, v, z]), h)
        r, v, z = x[:3], x[3:6], x[6:]
        out_r.append(r - X_STAR * (z[:3] + S_STAR)); out_v.append(v - z[3:6]); out_a.append(a_leader(t + h) - z[7:])
    return h * np.arange(1, n + 1), np.array(out_r), np.array(out_v), np.array(out_a), z


def _acc_est(tau_c, omega=1.5, omega_a=0.75, lam=0.0):
    return AccelHiddenEstimator(X_STAR, S_STAR, M, G, omega=omega, omega_a=omega_a, lam=lam, tau_c=tau_c)


def test_c1_gains_place_the_poles():
    for w, wa in ((1.5, 0.75), (1.0, 1.0), (2.0, 0.5)):
        L1, L2, L3 = third_order_gains(w, wa)
        np.testing.assert_allclose(np.sort(np.roots([1, L1, L2, L3]).real), np.sort([-w, -w, -wa]), atol=1e-5)


def test_c1_stage_one_exact_for_constant_leader_acceleration():
    # (N4.2) with a_hat = a_i constant and lam = 0: errors stay zero while the follower manoeuvres
    a_i = np.array([0.2, -0.1, 0.05])
    acc = lambda t: np.array([0.5 * np.sin(t), -0.3, 0.2 * np.cos(2 * t)])
    _, rt, vt, at, z = _run_acc(_acc_est(np.inf), lambda t: a_i, acc, lambda t: np.zeros(3), T=5.0)
    assert max(np.abs(rt).max(), np.abs(vt).max(), np.abs(at).max()) < 1e-9
    assert z[6] == 0.7


def test_c1_stage_one_fade():
    # a_hat decays as e^(-lam tau); with a_i = a_hat(0) held by the leader the velocity error is a0 (tau - (1 - e^-lt)/l)
    lam, a0 = 0.5, np.array([0.2, 0.0, 0.0])
    t, _, vt, at, _ = _run_acc(_acc_est(np.inf, lam=lam), lambda t: a0, lambda t: np.zeros(3),
                               lambda t: np.zeros(3), T=4.0)
    np.testing.assert_allclose(at[:, 0], 0.2 * (1 - np.exp(-lam * t)), atol=1e-9)
    np.testing.assert_allclose(vt[:, 0], 0.2 * (t - (1 - np.exp(-lam * t)) / lam), atol=1e-8)


def test_c1_stage_two_removes_constant_acceleration_offset():
    # constant leader acceleration, a_hat starting at 0: the third-order observer converges to zero error, while
    # note 2's stage 2 keeps the offset zeta / omega^2 in position
    a_i = np.array([0.0, 0.3, 0.0])
    t, rt, vt, at, _ = _run_acc(_acc_est(0.0), lambda t: a_i, lambda t: np.zeros(3), lambda t: np.zeros(3),
                                T=40.0, h=2e-3, a_hat0=np.zeros(3))
    assert max(np.abs(rt[-1]).max(), np.abs(vt[-1]).max(), np.abs(at[-1]).max()) < 1e-6
    old = TwoStageHiddenEstimator(X_STAR, S_STAR, M, G, omega=1.5, tau_c=0.0)
    _, rt2, _, _ = _run(old, lambda t: a_i, lambda t: np.zeros(3), lambda t: np.zeros(3), T=40.0, h=2e-3)
    assert abs(rt2[-1, 1]) == pytest.approx(0.3 / 1.5 ** 2, rel=1e-4)


def test_c1_stage_two_jerk_response_never_exceeds_prediction_drift():
    # kernel of jerk -> r_tilde in stage 2 is 1/((s+w)^2 (s+wa)), a convolution of positive exponentials <= t^2/2,
    # so from an exact start |r_tilde| <= J t^3 / 6 = stage 1's drift with the acceleration held (note 4 §5)
    J = 0.4
    rng = np.random.default_rng(1)
    signs = rng.choice([-1.0, 1.0], (60, 3))
    def a_leader(t):                                   # piecewise-linear acceleration, |da/dt| = J per axis
        k, a = min(int(t / 0.2), 59), np.zeros(3)
        for i in range(k):
            a = a + J * 0.2 * signs[i]
        return a + J * (t - 0.2 * k) * signs[k]
    t, rt, _, _, _ = _run_acc(_acc_est(0.0), a_leader, lambda t: np.zeros(3), lambda t: np.zeros(3), T=10.0, h=2e-3)
    assert np.all(np.abs(rt) <= J * t[:, None] ** 3 / 6 + 1e-9)


def test_c1_noise_floor_matches_estimator_with_held_noise():
    rng = np.random.default_rng(4)
    sigma, Ts, T, h = 0.26, 0.05, 300.0, 5e-3
    noise = rng.normal(0.0, sigma, (int(T / Ts) + 2, 3))
    t, rt, vt, _, _ = _run_acc(_acc_est(0.0), lambda t: np.zeros(3), lambda t: np.zeros(3),
                               lambda t: noise[int(t / Ts + 1e-9)], T, h)
    Nr, Nv = third_order_noise_rms(1.5, 0.75, sigma, Ts)
    np.testing.assert_allclose(rt[t > 20.0].std(axis=0), Nr, rtol=0.1)
    np.testing.assert_allclose(vt[t > 20.0].std(axis=0), Nv, rtol=0.1)


def test_c1_noise_table_of_note_4():
    for (w, wa), (nr, nv) in {(1.0, 1.0): (0.084, 0.078), (1.5, 1.5): (0.103, 0.142), (1.5, 0.75): (0.093, 0.103),
                              (1.5, 0.5): (0.090, 0.088), (2.0, 0.5): (0.101, 0.123)}.items():
        r, v = third_order_noise_rms(w, wa, 0.262, 0.05)
        assert (round(r, 3), round(v, 3)) == (nr, nv)


def test_c1_switch_time_rule():
    N3 = third_order_noise_rms(1.5, 0.75, 0.262, 0.05)[0]
    assert switch_time_jerk(1.5, 0.75, 0.47, 0.262, 0.05) == pytest.approx((6 * N3 / 0.47) ** (1 / 3))
    assert switch_time_jerk(1.5, 0.75, 0.0, 0.262, 0.05) == float("inf")


def test_c1_no_measurement_means_prediction():
    est = _acc_est(0.0, lam=0.5)
    z = np.concatenate([np.zeros(3), np.ones(3), [0.0], [0.1, 0.2, 0.3]])
    np.testing.assert_allclose(est.derivatives(z, 5.0, M * G * E3, None),
                               np.concatenate([np.ones(3) / X_STAR, [0.1, 0.2, 0.3], [0.0], [-0.05, -0.1, -0.15]]),
                               atol=1e-12)
