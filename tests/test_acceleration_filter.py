"""Tests for the leader-acceleration filter (src/vsfc/acceleration_filter.py), maths note 4 §2, eq. (N4.1)."""

import numpy as np
import pytest

from vsfc.acceleration_filter import AccelerationFilter
from vsfc.dynamics import E3
from vsfc.sim.integrators import rk4_step

X_STAR, M, G = 4.0, 1.3, 9.81


def _run(filt, a_leader, follower_acc, T, h=1e-3, v0=(0.3, -0.2, 0.1), q0=None):
    """True relative velocity v_dot = a_i - a_j (eq. (5), translational part) with the camera rate e_dot = v / x*,
    and the filter. a_leader(t), follower_acc(t) (3,); a_j held over each step (ZOH) like the thrust, which is
    m (g e3 - a_j). Returns times, a_tilde (K, 3), v_tilde (K, 3)."""
    v = np.array(v0, float)
    q = np.concatenate([v, a_leader(0.0)]) if q0 is None else np.asarray(q0, float)
    n = int(round(T / h)); out_a, out_v = [], []
    for k in range(n):
        t = k * h
        acc_j = follower_acc(t)
        thrust = M * (G * E3 - acc_j)

        def f(tt, xx):
            vv, qq = xx[:3], xx[3:]
            return np.concatenate([a_leader(tt) - acc_j, filt.derivatives(qq, vv / X_STAR, thrust)])
        x = rk4_step(f, t, np.concatenate([v, q]), h)
        v, q = x[:3], x[3:]
        out_a.append(a_leader(t + h) - q[3:]); out_v.append(v - q[:3])
    return h * np.arange(1, n + 1), np.array(out_a), np.array(out_v)


def test_constant_leader_acceleration_is_tracked_exactly():
    # error dynamics are homogeneous when a_i is constant: from an exact start the filter stays exact, whatever the
    # follower does
    filt = AccelerationFilter(X_STAR, M, G, omega_v=2.0)
    a_i = np.array([0.2, -0.1, 0.05])
    acc = lambda t: np.array([0.5 * np.sin(t), -0.3, 0.2 * np.cos(2 * t)])
    _, at, vt = _run(filt, lambda t: a_i, acc, T=5.0)
    assert np.abs(at).max() < 1e-9 and np.abs(vt).max() < 1e-9


def test_converges_from_a_wrong_start():
    filt = AccelerationFilter(X_STAR, M, G, omega_v=2.0)
    a_i = np.array([0.2, -0.1, 0.05])
    t, at, _ = _run(filt, lambda t: a_i, lambda t: np.zeros(3), T=10.0, q0=np.zeros(6))
    assert np.abs(at[t > 8.0]).max() < 1e-4 * np.abs(a_i).max() * 10


def test_jump_response_matches_closed_form():
    # a_i jumps by D at t0 (on the step grid): a_tilde = D e^(-w tau)(1 + w tau), between 0 and D
    w, t0, D = 1.5, 1.0, np.array([0.14, -0.1, 0.0])
    filt = AccelerationFilter(X_STAR, M, G, omega_v=w)
    a_leader = lambda t: np.zeros(3) if t < t0 - 1e-12 else D
    t, at, _ = _run(filt, a_leader, lambda t: np.zeros(3), T=6.0, h=1e-3)
    tau = t - t0
    expected = np.where(tau[:, None] >= 0, D * (np.exp(-w * tau) * (1 + w * tau))[:, None], 0.0)
    np.testing.assert_allclose(at, expected, atol=2e-4)
    assert np.all(np.abs(at) <= np.abs(D) + 1e-9)


@pytest.mark.parametrize("w", [0.75, 1.5, 3.0])
def test_sinusoid_amplitude_and_jerk_bound(w):
    # a_i = c sin(nu t): steady |a_tilde| = c nu |H(j nu)|, H = (s + 2w)/(s + w)^2, and <= 2 J / w with J = c nu
    c, nu = 0.3, 0.6
    filt = AccelerationFilter(X_STAR, M, G, omega_v=w)
    a_leader = lambda t: np.array([c * np.sin(nu * t), 0.0, 0.0])
    t, at, _ = _run(filt, a_leader, lambda t: np.zeros(3), T=40.0, h=2e-3)
    s = 1j * nu
    amp = c * nu * abs((s + 2 * w) / (s + w) ** 2)
    steady = np.abs(at[t > 40.0 - 2 * np.pi / nu * 2, 0]).max()
    assert steady == pytest.approx(amp, rel=2e-3)
    assert steady <= filt.jerk_bound_error(c * nu) + 1e-12


def test_restart_sets_velocity_and_keeps_acceleration():
    filt = AccelerationFilter(X_STAR, M, G, omega_v=1.0)
    q = filt.restart(np.array([9.0, 9.0, 9.0, 0.1, 0.2, 0.3]), np.array([0.1, 0.0, -0.05]))
    np.testing.assert_allclose(q, [0.4, 0.0, -0.2, 0.1, 0.2, 0.3])
