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
    assert switch_time(2.0, 1.0, 1.15) == pytest.approx(np.sqrt(2 * Br), rel=1e-12)
    assert switch_time(2.0, 0.0, 1.15) == float("inf")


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
