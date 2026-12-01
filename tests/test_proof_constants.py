"""Tests for the rigorous estimation-theorem constants (scripts/proof_constants.py, maths note 5, D65).

Each bound is checked against direct simulation of the error equations with adversarial-ish bounded inputs."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from proof_constants import (X_STAR, c1_filter, c1_hidden, note2_hidden, recursion,  # noqa: E402
                             visible_rate)
from vsfc.hidden_estimator import third_order_gains  # noqa: E402


def _rk4(f, y, t, h):
    k1 = f(t, y); k2 = f(t + h / 2, y + h / 2 * k1); k3 = f(t + h / 2, y + h / 2 * k2); k4 = f(t + h, y + h * k3)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def _bounded_signal(rng, bound, n_pieces, T, dim=3):
    """Piecewise-constant 3-D signal with ||u|| = bound on random pieces (worst cases live on the boundary)."""
    pts = rng.normal(size=(n_pieces, dim))
    pts = bound * pts / np.linalg.norm(pts, axis=1, keepdims=True)
    return lambda t: pts[min(int(t / T * n_pieces), n_pieces - 1)]


@pytest.mark.parametrize("j,alpha,kappa", [(2, 5.0, 5.0), (3, 5.0, 55.0)])
def test_visible_bound_n5_1(j, alpha, kappa):
    # paper eq. (7) in y = (r_tilde, v_tilde) = (x* e_tilde, v_tilde), any adaptive gain zeta_hat >= 0 (here varying),
    # boundary layer eps: ||y(t)|| <= e^(-lam t) ||y0|| + zeta / lam
    lam, zeta, eps, h, T = visible_rate(alpha, kappa), 0.5, 0.05, 1e-3, 6.0
    rng = np.random.default_rng(j)
    for trial in range(3):
        a = _bounded_signal(rng, zeta, 30, T)
        zh = lambda t: 0.3 + 0.2 * np.sin(3 * t) ** 2
        def f(t, y):
            r, v = y[:3], y[3:]
            e = r / X_STAR
            sat = np.clip(v / X_STAR / eps, -1, 1)
            return np.concatenate([X_STAR * (v / X_STAR - alpha * e), a(t) - zh(t) * sat + e / X_STAR
                                   - kappa * v / X_STAR])
        y = rng.normal(size=6) * 2.0
        n0 = np.linalg.norm(y)
        for k in range(int(T / h)):
            y = _rk4(f, y, k * h, h)
            t = (k + 1) * h
            assert np.linalg.norm(y) <= np.exp(-lam * t) * n0 + zeta / lam + 1e-9


def _check_hidden(rhs, n_state, h1, h0, zeta, w_bar, T, rng, trials=4, h=2e-3):
    worst = 0.0
    for _ in range(trials):
        a = _bounded_signal(rng, zeta, 25, T)
        w = _bounded_signal(rng, w_bar, 200, T)                     # held UWB-like error, 20 Hz over 10 s
        y = rng.normal(size=3 * n_state)
        n0 = np.linalg.norm(y)
        for k in range(int(T / h)):
            y = _rk4(lambda t, yy: rhs(t, yy, a, w), y, k * h, h)
            ratio = np.linalg.norm(y) / (h1 * n0 + h0)
            worst = max(worst, ratio)
    assert worst <= 1.0 + 1e-9
    return worst


def test_note2_hidden_bound_any_length():
    omega, tau_c, zeta, w_bar = 1.5, 0.9, 0.2, 0.5
    c = note2_hidden(omega, tau_c, zeta, w_bar)
    def rhs(t, y, a, w):
        r, v = y[:3], y[3:]
        if t < tau_c:
            return np.concatenate([v, a(t)])
        return np.concatenate([-2 * omega * (r + w(t)) + v, a(t) - omega ** 2 * (r + w(t))])
    worst = _check_hidden(rhs, 2, c["h1"], c["h0"], zeta, w_bar, 10.0, np.random.default_rng(5))
    print(f"note 2: worst ratio to the bound {worst:.3f}")


def test_c1_hidden_bound_any_length():
    omega, omega_a, lam_f, tau_c, zeta, w_bar = 1.5, 0.75, 0.2, 1.2, 0.2, 0.5
    c = c1_hidden(omega, omega_a, lam_f, tau_c, zeta, w_bar)
    L1, L2, L3 = third_order_gains(omega, omega_a)
    def rhs(t, y, a, w):
        r, v, ah = y[:3], y[3:6], y[6:]
        if t < tau_c:
            return np.concatenate([v, a(t) - ah, -lam_f * ah])
        y_ = r + w(t)
        return np.concatenate([-L1 * y_ + v, a(t) - ah - L2 * y_, L3 * y_])
    worst = _check_hidden(rhs, 3, c["h1"], c["h0"], zeta, w_bar, 10.0, np.random.default_rng(6))
    print(f"C1: worst ratio to the bound {worst:.3f}")


def test_c1_filter_bound():
    f = c1_filter(2.0)
    k1, k2, zeta, h, T = 4.0, 4.0, 0.3, 2e-3, 8.0
    rng = np.random.default_rng(7)
    a = _bounded_signal(rng, zeta, 20, T)
    q = rng.normal(size=6)
    n0 = np.linalg.norm(q)
    rhs = lambda t, q: np.concatenate([a(t) - q[3:] - k1 * q[:3], k2 * q[:3]])
    for k in range(int(T / h)):
        q = _rk4(rhs, q, k * h, h)
        t = (k + 1) * h
        assert np.linalg.norm(q) <= f["c_f"] * np.exp(-f["sigma"] * t) * n0 + f["g_f"] * zeta + 1e-9


def test_recursion_fixed_point():
    r = recursion(h1=1.5, h0=2.0, lam=1.0, zeta=0.2, T=1.0)
    rho = np.exp(-1.0) * 1.5
    assert r["rho"] == pytest.approx(rho) and r["T_min"] == pytest.approx(np.log(1.5))
    X = r["X_fix"]
    assert X == pytest.approx(np.exp(-1.0) * (1.5 * X + 2.0) + 0.2)
    assert "X_fix" not in recursion(h1=3.0, h0=1.0, lam=1.0, zeta=0.2, T=0.5)       # rho > 1: no fixed point


def test_lemma1_rotation_angle_bound():
    # note 5 §2: the angle of exp(-sk(b)) exp(sk(a)) is at most ||a - b|| (||a||, ||b|| < pi), so the residual
    # direction error after bias correction is at most ||phi_b + phi_n - phi_hat_b|| exactly (no second-order term)
    rng = np.random.default_rng(8)
    for scale in (0.05, 0.5, 1.2):
        a, b = rng.normal(0, scale, (20000, 3)), rng.normal(0, scale, (20000, 3))
        keep = (np.linalg.norm(a, axis=1) < np.pi) & (np.linalg.norm(b, axis=1) < np.pi)
        ang = (Rot.from_rotvec(b[keep]).inv() * Rot.from_rotvec(a[keep])).magnitude()
        assert np.all(ang <= np.linalg.norm(a[keep] - b[keep], axis=1) * (1 + 1e-9) + 1e-12)
