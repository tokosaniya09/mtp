"""Tests for the per-component bounds and Theorem 2' (scripts/proof_formation.py, maths note 5 §5.1 and §7.1, D67,
D68). Each bound is checked against direct simulation of the error equations with bounded inputs on the boundary."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from proof_formation import c1_jerk, note2, switched_kernels  # noqa: E402
from vsfc.hidden_estimator import third_order_gains  # noqa: E402


def _rk4(f, y, t, h):
    k1 = f(t, y); k2 = f(t + h / 2, y + h / 2 * k1); k3 = f(t + h / 2, y + h / 2 * k2); k4 = f(t + h, y + h * k3)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def _held(rng, bound, n, T):
    pts = rng.normal(size=(n, 3)); pts = bound * pts / np.linalg.norm(pts, axis=1, keepdims=True)
    return lambda t: pts[min(int(t / T * n), n - 1)]


def _rotating(rng, zeta, J, n, T):
    """a(t) = zeta (cos th e1 + sin th e2), th_dot = +-J/zeta switching on n random pieces: ||a|| = zeta,
    ||a_dot|| = J exactly."""
    e1, e2 = np.linalg.qr(rng.normal(size=(3, 2)))[0].T
    sgn = rng.choice([-1.0, 1.0], size=n); th0 = rng.uniform(0, 2 * np.pi); rate = J / zeta
    edges = np.linspace(0, T, n + 1)
    th_edges = th0 + np.concatenate([[0], np.cumsum(sgn * rate * np.diff(edges))])
    def a(t):
        k = min(int(t / T * n), n - 1)
        th = th_edges[k] + sgn[k] * rate * (t - edges[k])
        return zeta * (np.cos(th) * e1 + np.sin(th) * e2)
    return a


def test_switched_kernels_double_integrator_stage1():
    # stage 1 only (tau_c long, horizon tiny): r = v0 tau + int (tau - s) a ds -> sup over tau <= tau_c of
    # |Phi_rv| = tau_c and of the a-kernel into r = tau_c^2 / 2, into v = tau_c
    A1 = np.array([[0, 1], [0, 0.]]); A2 = -np.eye(2); g = np.array([0, 1.])
    K = switched_kernels(A1, A2, {"a": (g, None)}, tau_c=1.0, h=1e-3, horizon=0.01, every=1)
    assert K["init"][0, 1] == pytest.approx(1.0, abs=2e-3)
    assert K["a"][0] == pytest.approx(0.5, abs=2e-3) and K["a"][1] == pytest.approx(1.0, abs=2e-3)


def test_note2_per_component_bound():
    omega, tau_c, zeta, w_bar, T, h = 1.5, 0.57, 0.5, 0.47, 10.0, 2e-3
    K = note2(omega, tau_c)
    rng = np.random.default_rng(11)
    worst = 0.0
    for _ in range(4):
        a = _held(rng, zeta, 25, T); w = _held(rng, w_bar, 200, T)
        v0 = rng.normal(size=3); y = np.concatenate([np.zeros(3), v0])
        bound = [K["init"][k, 1] * np.linalg.norm(v0) + K["a"][k] * zeta + K["w"][k] * w_bar for k in (0, 1)]
        def f(t, y):
            r, v = y[:3], y[3:]
            if t < tau_c:
                return np.concatenate([v, a(t)])
            return np.concatenate([-2 * omega * (r + w(t)) + v, a(t) - omega ** 2 * (r + w(t))])
        for i in range(int(T / h)):
            y = _rk4(f, y, i * h, h)
            for k in (0, 1):
                worst = max(worst, np.linalg.norm(y[3 * k:3 * k + 3]) / bound[k])
    assert worst <= 1.0 + 1e-6
    print(f"note 2 per-component: worst ratio {worst:.3f}")


def test_theorem2prime_hidden_bound():
    # C1 under a jerk bound: true acceleration rotates (||a|| = zeta, ||a_dot|| = J); a_hat fades in stage 1 and
    # follows (N4.3) in stage 2; the bound is on (r_tilde, v_tilde, a_tilde = a - a_hat) per component
    omega, omega_a, lam_f, tau_c, zeta, J, w_bar, T, h = 1.5, 0.75, 0.2, 1.04, 0.5, 0.47, 0.47, 10.0, 2e-3
    L1, L2, L3 = third_order_gains(omega, omega_a)
    K = c1_jerk(omega, omega_a, lam_f, tau_c)
    rng = np.random.default_rng(12)
    worst = 0.0
    for _ in range(4):
        a = _rotating(rng, zeta, J, 12, T); w = _held(rng, w_bar, 200, T)
        v0 = rng.normal(size=3) * 0.5
        ah0 = a(0.0) - rng.normal(size=3) * 0.2                 # a_tilde_0 = a(0) - a_hat_0
        y = np.concatenate([np.zeros(3), v0, ah0])            # state (r_tilde, v_tilde, a_hat)
        at0 = a(0.0) - ah0
        drive = lambda k: K["j1"][k] * (J + lam_f * zeta) + K["j2"][k] * J + K["w"][k] * w_bar
        bound = [K["init"][k, 1] * np.linalg.norm(v0) + K["init"][k, 2] * np.linalg.norm(at0) + drive(k)
                 for k in range(3)]
        def f(t, y):
            r, v, ah = y[:3], y[3:6], y[6:]
            if t < tau_c:
                return np.concatenate([v, a(t) - ah, -lam_f * ah])
            yy = r + w(t)
            return np.concatenate([-L1 * yy + v, a(t) - ah - L2 * yy, L3 * yy])
        for i in range(int(T / h)):
            y = _rk4(f, y, i * h, h)
            t = (i + 1) * h
            comps = (y[:3], y[3:6], a(t) - y[6:])
            for k in range(3):
                worst = max(worst, np.linalg.norm(comps[k]) / bound[k])
    assert worst <= 1.0 + 1e-6
    print(f"Theorem 2' hidden: worst ratio {worst:.3f}")


def test_visible_filter_exact_formula():
    # (N4.1) error (e_b, a_tilde), e_b(0) = 0: |a_tilde(T)| <= (1 + w T) e^(-w T) |a_tilde_0| + (2 / w) J
    wv, J, h, T = 2.0, 0.3, 1e-3, 3.0
    rng = np.random.default_rng(13)
    for _ in range(3):
        zeta = 0.5
        a = _rotating(rng, zeta, J, 8, T)
        ah = a(0.0) + rng.normal(size=3) * 0.4
        vb_err = np.zeros(3)                                   # e_b = v - v_bar
        q = np.concatenate([vb_err, ah])
        at0 = np.linalg.norm(a(0.0) - ah)
        f = lambda t, q: np.concatenate([a(t) - q[3:] - 2 * wv * q[:3], wv ** 2 * q[:3]])
        for i in range(int(T / h)):
            q = _rk4(f, q, i * h, h)
            t = (i + 1) * h
            assert np.linalg.norm(a(t) - q[3:]) <= (1 + wv * t) * np.exp(-wv * t) * at0 + 2 * J / wv + 1e-9


@pytest.mark.parametrize("omega_a", [None, 0.75])
def test_proposition3_sinusoid_steady_state(omega_a):
    # simulate stage 2 with a_i = sin(nu t) per axis, no noise; the steady amplitude matches sinusoid_gains
    from proof_formation import sinusoid_gains
    omega, nu, h = 1.5, 0.4, 2e-3
    T = 80.0
    if omega_a is None:
        f = lambda t, y: np.array([-2 * omega * y[0] + y[1], np.sin(nu * t) - omega ** 2 * y[0]])
        y = np.zeros(2)
    else:
        L1, L2, L3 = third_order_gains(omega, omega_a)
        f = lambda t, y: np.array([-L1 * y[0] + y[1], np.sin(nu * t) - y[2] - L2 * y[0], L3 * y[0]])
        y = np.zeros(3)
    peaks = np.zeros(2)
    for i in range(int(T / h)):
        y = _rk4(f, y, i * h, h)
        if (i + 1) * h > T - 2 * np.pi / nu:                   # last full period
            peaks = np.maximum(peaks, np.abs(y[:2]))
    gr, gv = sinusoid_gains(nu, omega, omega_a)
    assert peaks[0] == pytest.approx(gr, rel=1e-2) and peaks[1] == pytest.approx(gv, rel=1e-2)
