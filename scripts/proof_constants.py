"""Constants of the estimation theorem made rigorous (maths note 5; note 2 §5.2, note 3 §2, note 4 §6; D65).

[Derived] All error systems are written in the physical coordinates y = (r_tilde [m], v_tilde [m/s]) (C1 adds the
acceleration estimate a_hat [m/s^2]). Each is (per-axis matrix) kron I3 with inputs bounded in the 3-D norm
(Assumption 1: ||a_i|| <= zeta; Lemma 1': ||w|| <= w_bar), so every gain below, computed for one axis with vector
kernels, bounds the 3-D norms directly (note 5 §2; no sqrt(3) factor).

Quantities (note 5 §3-§5):
    lam_vis   visible decay rate in the y norm: ||y(t)|| <= e^(-lam t) ||y(0)|| + zeta / lam        (N5.1)
    p1, q1    stage 1: sup_{tau <= tau_c} ||Phi1(tau)||, zeta * int_0^tau_c ||Phi1(s) g_a|| ds
    cL        stage 2 overshoot sup_t ||e^(A2 t)||
    ga, gw    stage 2 L1 gains: int ||e^(A2 s) g|| ds for the inputs a_i and w
    h1, h0    hidden interval of any length: sup ||y|| <= h1 ||y0|| + h0, h1 = cL p1, h0 = cL q1 + ga zeta + gw w_bar
    T_min     minimum visible time: rho = e^(-lam T) h1 < 1  <=>  T > ln(h1) / lam                (N5.4)
    X_ult     ultimate bound on ||y|| for visible intervals >= T (note 5 §4)
C1 (note 4): visible filter (v_tilde_b, a_hat) with decay sigma_f and overshoot c_f; hidden h1, h0 for the 3-state
error (r_tilde, v_tilde, a_hat); rank-one recursion, rho = h1 (e^(-lam T) + c_f e^(-sigma_f T)) (N5.6).

Run:  .\\.venv\\Scripts\\python.exe scripts\\proof_constants.py
Writes results/phase3/proof/constants.txt
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase3" / "proof"
sys.path.insert(0, str(ROOT / "src"))
from vsfc.hidden_estimator import switch_time_jerk, switch_time_typical, third_order_gains  # noqa: E402

X_STAR = 4.0
FOLLOWERS = {2: dict(alpha=5.0, kappa=5.0), 3: dict(alpha=5.0, kappa=55.0)}      # [Paper] Sec. VI gains


# ---- visible mode -----------------------------------------------------------------------------------------------

def visible_rate(alpha: float, kappa: float, x_star: float = X_STAR) -> float:
    """lam_min of M in y = (r_tilde, v_tilde) (note 5 §3.1): W = (||r_tilde||^2 + ||v_tilde||^2)/2 along paper
    eq. (7) gives W_dot <= -y^T M y + zeta ||v_tilde|| with M = [[alpha, -c], [-c, kappa/x*]], c = (1 + 1/x*^2)/2."""
    c = 0.5 * (1.0 + 1.0 / x_star ** 2)
    return float(np.linalg.eigvalsh(np.array([[alpha, -c], [-c, kappa / x_star]]))[0])


# ---- generic LTI helpers ----------------------------------------------------------------------------------------

def overshoot(A: np.ndarray, rate: float = 0.0, T: float | None = None, n: int = 4001) -> float:
    """sup_t ||e^(A t)|| e^(rate t) on a fine grid (rate < -max Re eig(A) so it is finite)."""
    decay = -np.max(np.linalg.eigvals(A).real)
    T = T or 40.0 / max(decay - rate, 1e-3)
    return float(max(np.linalg.norm(expm(A * t), 2) * np.exp(rate * t) for t in np.linspace(0.0, T, n)))


def l1_gain(A: np.ndarray, g: np.ndarray, T: float | None = None) -> float:
    """int_0^inf ||e^(A s) g|| ds (vector kernel, 2-norm)."""
    decay = -np.max(np.linalg.eigvals(A).real)
    T = T or 60.0 / decay
    return float(quad(lambda s: np.linalg.norm(expm(A * s) @ g), 0.0, T, limit=400)[0])


def stage1_constants(Phi, g_a: np.ndarray, tau_c: float, zeta: float, n: int = 400) -> tuple[float, float]:
    """p1 = sup_{0 <= tau <= tau_c} ||Phi(tau)||, q1 = zeta int_0^tau_c ||Phi(s) g_a|| ds."""
    if not np.isfinite(tau_c):
        raise ValueError("stage 1 constants need a finite tau_c")
    ts = np.linspace(0.0, tau_c, n)
    p1 = max(np.linalg.norm(Phi(t), 2) for t in ts)
    q1 = zeta * quad(lambda s: np.linalg.norm(Phi(s) @ g_a), 0.0, tau_c, limit=200)[0]
    return float(p1), float(q1)


# ---- note 2 estimator ---------------------------------------------------------------------------------------------

def note2_hidden(omega: float, tau_c: float, zeta: float, w_bar: float) -> dict:
    """h1, h0 of a hidden interval of any length for the note 2 two-stage estimator (note 5 §3.2)."""
    A2 = np.array([[-2 * omega, 1.0], [-omega ** 2, 0.0]])
    g_a, g_w = np.array([0.0, 1.0]), np.array([-2 * omega, -omega ** 2])
    p1, q1 = stage1_constants(lambda t: np.array([[1.0, t], [0.0, 1.0]]), g_a, tau_c, zeta)
    cL, ga, gw = overshoot(A2), l1_gain(A2, g_a), l1_gain(A2, g_w)
    return dict(p1=p1, q1=q1, cL=cL, ga=ga, gw=gw, h1=cL * p1, h0=cL * q1 + ga * zeta + gw * w_bar)


def recursion(h1: float, h0: float, lam: float, zeta: float, T: float) -> dict:
    """Scalar recursion X+ <= e^(-lam T)(h1 X + h0) + zeta/lam (note 5 §4)."""
    rho = np.exp(-lam * T) * h1
    out = dict(rho=float(rho), T_min=float(max(np.log(h1), 0.0) / lam))
    if rho < 1:
        X = (np.exp(-lam * T) * h0 + zeta / lam) / (1 - rho)
        out.update(X_fix=float(X), X_ult=float(h1 * X + h0 + zeta / lam))
    return out


# ---- C1 -----------------------------------------------------------------------------------------------------------

def c1_hidden(omega: float, omega_a: float, lam_f: float, tau_c: float, zeta: float, w_bar: float) -> dict:
    """h1, h0 for C1 in z = (r_tilde, v_tilde, a_hat), input a_i (zeta only, no jerk bound) and w (note 5 §5).

    Stage 1 (N4.2): r_tilde' = v_tilde, v_tilde' = a_i - a_hat, a_hat' = -lam_f a_hat.
    Stage 2 (N4.3): r_tilde' = -L1 (r_tilde + w) + v_tilde, v_tilde' = a_i - a_hat - L2 (r_tilde + w),
                    a_hat' = L3 (r_tilde + w)."""
    L1, L2, L3 = third_order_gains(omega, omega_a)
    A1 = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, -lam_f]])
    A2 = np.array([[-L1, 1.0, 0.0], [-L2, 0.0, -1.0], [L3, 0.0, 0.0]])
    g_a, g_w = np.array([0.0, 1.0, 0.0]), np.array([-L1, -L2, L3])
    p1, q1 = stage1_constants(lambda t: expm(A1 * t), g_a, tau_c, zeta)
    cL, ga, gw = overshoot(A2), l1_gain(A2, g_a), l1_gain(A2, g_w)
    return dict(p1=p1, q1=q1, cL=cL, ga=ga, gw=gw, h1=cL * p1, h0=cL * q1 + ga * zeta + gw * w_bar)


def c1_filter(omega_v: float) -> dict:
    """Visible filter (N4.1) in (v_tilde_b, a_hat): v_tilde_b' = a_i - a_hat - k1 v_tilde_b, a_hat' = k2 v_tilde_b.
    ||q(t)|| <= c_f e^(-sigma t) ||q(0)|| + g_f zeta with sigma = omega_v / 2 [Eng choice of the rate]."""
    k1, k2 = 2 * omega_v, omega_v ** 2
    A = np.array([[-k1, -1.0], [k2, 0.0]])
    sigma = 0.5 * omega_v
    return dict(sigma=sigma, c_f=overshoot(A, rate=sigma), g_f=l1_gain(A, np.array([1.0, 0.0])))


def c1_recursion(hid: dict, filt: dict, lam: float, zeta: float, T: float) -> dict:
    """Rank-one comparison recursion on (X, Y) = (||(r_tilde, v_tilde)||, ||(v_tilde_b, a_hat)||) at gap starts:
    end of the gap: both <= h1 (X + Y) + h0; visible interval T: X+ <= e^(-lam T) (.) + zeta/lam,
    Y+ <= c_f e^(-sigma T) (.) + g_f zeta (v_tilde_b reset to 0 at re-acquisition). rho = h1 (e^(-lam T) +
    c_f e^(-sigma T)) (N5.6)."""
    h1, h0 = hid["h1"], hid["h0"]
    ex, ey = np.exp(-lam * T), filt["c_f"] * np.exp(-filt["sigma"] * T)
    rho = h1 * (ex + ey)
    f = lambda t: h1 * (np.exp(-lam * t) + filt["c_f"] * np.exp(-filt["sigma"] * t)) - 1.0
    T_min = 0.0 if f(0.0) < 0 else float(brentq(f, 0.0, 200.0))
    out = dict(rho=float(rho), T_min=T_min)
    if rho < 1:
        S = (h0 * (ex + ey) + zeta / lam + filt["g_f"] * zeta) / (1 - rho)       # S = X + Y fixed point
        out.update(S_fix=float(S), Z_ult=float(h1 * S + h0 + zeta / lam))
    return out


# ---- report -------------------------------------------------------------------------------------------------------

def w_bar_example(r_bar: float, theta_deg: float, nu_bar: float, v_bar: float, T_s: float) -> float:
    """Lemma 1' (note 5 §2): ||w|| <= r_bar theta + nu_bar + v_bar T_s (held samples)."""
    return r_bar * np.deg2rad(theta_deg) + nu_bar + v_bar * T_s


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()

    def p(s=""):
        print(s); buf.write(s + "\n")

    r_bar, theta, nu, vb, Ts = float(np.linalg.norm([4.0, 1.0, 1.0])) + 1.0, 11.0, 0.2, 1.0, 0.05
    w_bar = w_bar_example(r_bar, theta, nu, vb, Ts)
    sigma_w = np.sqrt(18.0) * np.deg2rad(5.0) / np.sqrt(2.0)
    p("Constants of the estimation theorem, maths note 5 (y = (r_tilde m, v_tilde m/s); 3-D norms, no sqrt(3))")
    p(f"[Example] Lemma 1': r_bar {r_bar:.2f} m (|Delta| + 1 m), theta {theta:.0f} deg (2 x 5 deg noise + 1 deg "
      f"residual bias), nu_bar {nu} m, v_bar {vb} m/s, T_s {Ts} s -> w_bar {w_bar:.3f} m")
    for j, f in FOLLOWERS.items():
        lam = visible_rate(**f)
        p(f"\nfollower {j}: visible rate lam = {lam:.3f} 1/s (note 3's mixed norm: see note 5 §3.1)")
        for zeta in (0.2, 0.5):
            tc2 = switch_time_typical(1.5, zeta, sigma_w, Ts)
            h = note2_hidden(1.5, tc2, zeta, w_bar)
            p(f"  note 2 estimator, omega 1.5, zeta {zeta}, tau_c (N2.8) {tc2:.2f} s: p1 {h['p1']:.3f} q1 {h['q1']:.3f}"
              f" cL {h['cL']:.3f} ga {h['ga']:.3f} gw {h['gw']:.3f} -> h1 {h['h1']:.3f} h0 {h['h0']:.3f}")
            r = recursion(h["h1"], h["h0"], lam, zeta, 2.0 * max(np.log(h["h1"]) / lam, 0.25))
            p(f"    T_min {r['T_min']:.2f} s; with T = 2 T_min: rho {r['rho']:.3f}, ultimate ||y|| <= "
              f"{r.get('X_ult', float('nan')):.2f}")
            tc1 = switch_time_jerk(1.5, 0.75, zeta * 1.0, sigma_w, Ts)
            hc = c1_hidden(1.5, 0.75, 0.2, tc1, zeta, w_bar)
            fl = c1_filter(2.0)
            p(f"  C1, omega 1.5, omega_a 0.75, fade 0.2, omega_v 2, zeta {zeta}, tau_c (jerk rule) {tc1:.2f} s: "
              f"p1 {hc['p1']:.3f} q1 {hc['q1']:.3f} cL {hc['cL']:.3f} ga {hc['ga']:.3f} gw {hc['gw']:.3f} -> "
              f"h1 {hc['h1']:.3f} h0 {hc['h0']:.3f}; filter c_f {fl['c_f']:.3f} sigma {fl['sigma']:.2f} g_f {fl['g_f']:.3f}")
            rc = c1_recursion(hc, fl, lam, zeta, 1.0)
            rc2 = c1_recursion(hc, fl, lam, zeta, 2.0 * rc["T_min"] if rc["T_min"] > 0 else 1.0)
            p(f"    T_min {rc['T_min']:.2f} s; with T = 2 T_min: rho {rc2['rho']:.3f}, ultimate ||z|| <= "
              f"{rc2.get('Z_ult', float('nan')):.2f}")
    (OUT / "constants.txt").write_text(buf.getvalue(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
