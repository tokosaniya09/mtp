"""Phase 2 constants, worked examples and check C13 (docs/phase2_maths_note2.md, docs/phase2_maths_note3.md).

[Eng] analysis script, not a simulation of the method. Everything is per axis (the observer's error bound, the
two-stage hidden estimator and the learned outer-loop controller all act per axis; see note 3 §1).

Run:  .\\.venv\\Scripts\\python.exe scripts\\phase2_constants.py
Writes results/phase2_constants/constants.txt and results/phase3/stiff/c13.txt (check C13 for the paper and the
stiff controller, D60; needs results/phase3/q_trial from scripts/q_trial.py).
E30 (2026-11-30): stage-2 velocity bound B_v = 2 zeta/omega + 0.736 omega w_bar (note 2 had 0.736 zeta/omega).
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vsfc.hidden_estimator import ball_bounds  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase2_constants"

X_STAR = 4.0                       # [Paper] Delta_1j x-component, both followers
FOLLOWERS = {                      # [Paper] Sec. VI gains; beta/m with mu = deviation from hover (D14)
    2: dict(alpha=5.0, kappa=5.0, mass=1.3, beta=5.0),
    3: dict(alpha=5.0, kappa=55.0, mass=2.0, beta=5.0),
}
NU_BAR = 0.10                      # [Eng] UWB range noise bound (m), as in the quick study
DIST = float(np.linalg.norm([4.0, 1.0, 1.0]))   # [Paper] desired relative position of the marker, |Delta| (m)


def rot(phi: np.ndarray) -> np.ndarray:
    """Rotation matrix exp(sk(phi))."""
    th = np.linalg.norm(phi)
    if th < 1e-15:
        return np.eye(3)
    k = phi / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


# ---- worked examples for note 2 ------------------------------------------------------------------------------

def example_lemma1(p):
    p("== Example for note 2 §2 (Lemma 1) ==")
    r = np.array([4.0, 1.0, 1.0]); ell = r / np.linalg.norm(r)
    phi_b = np.deg2rad([0.0, 0.0, 10.0])          # 10 deg bias about the body z axis (follower level, R_j = I)
    phi_n = np.deg2rad([0.0, 3.0, 0.0])           # this reading's noise: 3 deg about body y
    nu = 0.05
    d = np.linalg.norm(r) + nu
    b = rot(phi_b + phi_n) @ ell
    for name, phi_hat in (("no calibration", np.zeros(3)), ("bias estimate 9.5 deg", np.deg2rad([0, 0, 9.5]))):
        bc = rot(-phi_hat) @ b
        z = d * bc
        theta = np.arccos(np.clip(bc @ ell, -1, 1))
        p(f"  {name}: z = {np.round(z, 3)}, |z - r| = {np.linalg.norm(z - r):.3f} m, "
          f"angle left = {np.rad2deg(theta):.2f} deg, bound |r| theta + nu_bar = "
          f"{np.linalg.norm(r) * theta + NU_BAR:.3f} m")


def two_stage_error(a_fn, w_fn, tau_c, omega, T, dt=1e-3, stage2=True):
    """Per-axis error of the hidden estimator, starting from zero error. Returns times and |r_tilde|."""
    n = int(round(T / dt)); rt, vt = 0.0, 0.0; out = np.empty(n + 1); out[0] = 0.0
    for k in range(n):
        t = k * dt
        if stage2 and t >= tau_c:
            L1, L2 = 2 * omega, omega ** 2
            w = w_fn(t)
            drt, dvt = -L1 * (rt + w) + vt, a_fn(t) - L2 * (rt + w)
        else:
            drt, dvt = vt, a_fn(t)
        rt, vt = rt + dt * drt, vt + dt * dvt
        out[k + 1] = rt
    return np.arange(n + 1) * dt, out


def example_two_stage(p):
    p("\n== Example for note 2 §3 (one sideways axis, leader pushes 1 m/s^2 the whole time, "
      "measurement off by +1.15 m (15 deg at 4 m) all the time) ==")
    omega, zeta, wbar = 2.0, 1.0, 1.15
    Br = zeta / omega ** 2 + 1.2707 * wbar
    tau_c = np.sqrt(2 * Br / zeta)
    p(f"  omega = {omega}/s, B_r = {Br:.2f} m, tau_c = {tau_c:.2f} s")
    t, pred = two_stage_error(lambda t: zeta, lambda t: wbar, tau_c, omega, 10.0, stage2=False)
    _, ours = two_stage_error(lambda t: zeta, lambda t: wbar, tau_c, omega, 10.0)
    _, ours_m = two_stage_error(lambda t: zeta, lambda t: -wbar, tau_c, omega, 10.0)
    p("  tau (s) | prediction only (m) | two-stage, error +1.15 (m) | two-stage, error -1.15 (m)")
    for tau in (0.5, 1.0, 1.5, tau_c, 2.5, 3.0, 4.0, 6.0, 10.0):
        k = int(round(tau / 1e-3))
        p(f"  {tau:5.2f}   | {abs(pred[k]):8.2f}            | {abs(ours[k]):8.2f}                   | {abs(ours_m[k]):8.2f}")


def example_bias(p, seed=0):
    p("\n== Example for note 2 §4 (bias calibration, 3 s visible at 20 Hz = 60 samples) ==")
    rng = np.random.default_rng(seed)
    ell = np.array([4.0, 1.0, 1.0]); ell /= np.linalg.norm(ell)
    phi_b = np.deg2rad([0.0, 0.0, 10.0])
    phi_b_perp = phi_b - ell * (ell @ phi_b)
    p(f"  true bias 10.00 deg about body z; part that moves the reading (perp. to line of sight): "
      f"{np.rad2deg(np.linalg.norm(phi_b_perp)):.2f} deg")
    for sigma_deg in (5.0, 15.0):
        ys = []
        for _ in range(60):
            phi_n = rng.normal(0, np.deg2rad(sigma_deg) / np.sqrt(2), 3)
            ys.append(rot(phi_b + phi_n) @ ell - ell)
        ybar = np.mean(ys, axis=0)
        phi_hat = np.cross(ell, ybar)
        p(f"  noise {sigma_deg:4.1f} deg: estimate {np.rad2deg(np.linalg.norm(phi_hat)):.2f} deg, "
          f"left after correction {np.rad2deg(np.linalg.norm(phi_b_perp - phi_hat)):.2f} deg "
          f"(sigma/sqrt(60) = {sigma_deg / np.sqrt(60):.2f} deg)")


# ---- constants for the theorem (note 3 §2) ---------------------------------------------------------------

def visible_rate(f):
    M = np.array([[f["alpha"], -1 / X_STAR], [-1 / X_STAR, f["kappa"] / X_STAR]])
    return float(np.linalg.eigvalsh(M)[0])


def stage2_matrix(omega):
    """Per-axis stage-2 error matrix in (e_tilde, v_tilde) coordinates (e_tilde = r_tilde / x*)."""
    return np.array([[-2 * omega, 1 / X_STAR], [-X_STAR * omega ** 2, 0.0]])


def overshoot(A, T=20.0, n=4001):
    return max(np.linalg.norm(expm(A * t), 2) for t in np.linspace(0, T, n))


def hidden_constants(omega, zeta, theta_deg):
    wbar = DIST * np.deg2rad(theta_deg) + NU_BAR
    Br, Bv = ball_bounds(omega, zeta, wbar)             # (N2.5), corrected (E30)
    tau_c = np.sqrt(2 * Br / zeta)
    Phi1 = np.array([[1.0, tau_c / X_STAR], [0.0, 1.0]])
    p1 = np.linalg.norm(Phi1, 2)
    q1 = np.hypot(zeta * tau_c ** 2 / (2 * X_STAR), zeta * tau_c)
    cL = overshoot(stage2_matrix(omega))
    B = np.hypot(Br / X_STAR, Bv)             # stage-2 ball in (e_tilde, v_tilde) norm
    return dict(wbar=wbar, Br=Br, Bv=Bv, tau_c=tau_c, p1=p1, q1=q1, cL=cL, B=B)


def constants(p):
    p("\n== Constants (note 3 §2), per axis, norm of (e_tilde, v_tilde), e_tilde = r_tilde / x* ==")
    for j, f in FOLLOWERS.items():
        lam = visible_rate(f)
        p(f"\n follower {j}: visible-mode rate lambda = {lam:.3f} /s (time constant {1 / lam:.2f} s), k_v = 1")
        for zeta in (0.5, 1.0):
            for theta in (5.0, 15.0):
                for omega in (1.0, 2.0):
                    h = hidden_constants(omega, zeta, theta)
                    gain = h["cL"] * h["p1"]
                    Ts_min = np.log(gain) / lam
                    ball_v = zeta / lam
                    # fixed point of X = e^{-lam Ts} (cL (p1 X + q1) + B) + zeta/lam, evaluated at Ts = 2 Ts_min
                    Ts = max(2 * Ts_min, 0.5)
                    rho = np.exp(-lam * Ts) * gain
                    Xinf = (np.exp(-lam * Ts) * (h["cL"] * h["q1"] + h["B"]) + ball_v) / (1 - rho)
                    sup = h["cL"] * (h["p1"] * Xinf + h["q1"]) + h["B"]
                    p(f"  zeta={zeta} theta={theta:4.1f} omega={omega}: tau_c={h['tau_c']:.2f} s, c_L={h['cL']:.2f}, "
                      f"p1={h['p1']:.2f}, Ts_min={Ts_min:.2f} s | with Ts={Ts:.2f} s: "
                      f"X_inf={Xinf:.2f}, worst error norm {sup:.2f} "
                      f"(position {X_STAR * sup:.2f} m if all in e_tilde; velocity {sup:.2f} m/s if all in v_tilde); "
                      f"visible ball zeta/lambda={ball_v:.2f}")


# ---- check C13: invariant level set of the learned critic under estimate error (note 3 §3) ---------------

def load_axis_networks(j, weights=None):
    d = np.load(weights or ROOT / "results" / "phase1_5" / f"weights_f{j}.npz")
    return d["w_c"][:8], d["W_a"][0]          # axis 1 (axes 2, 3 have nearly the same weights)


def V_and_grad(w, e, v):
    mons = [e**2, e*v, v**2, e**4, e**3*v, e**2*v**2, e*v**3, v**4]
    de = [2*e, v, 0*e, 4*e**3, 3*e**2*v, 2*e*v**2, v**3, 0*e]
    dv = [0*e, e, 2*v, 0*e, e**3, 2*e**2*v, 3*e*v**2, 4*v**3]
    return (sum(wi*m for wi, m in zip(w, mons)), sum(wi*m for wi, m in zip(w, de)),
            sum(wi*m for wi, m in zip(w, dv)))


def xi(Wa, e, v):
    return Wa[0]*e + Wa[1]*v + Wa[2]*e**3 + Wa[3]*e**2*v + Wa[4]*e*v**2 + Wa[5]*v**3


def c13_bound(j, E_bar, V_bar, zeta, e_max=3.0, v_max=12.0, n=601, nd=5, weights=None):
    f = FOLLOWERS[j]; w, Wa = load_axis_networks(j, weights); gain = f["beta"] / f["mass"]
    e, v = np.meshgrid(np.linspace(-e_max, e_max, n), np.linspace(-v_max, v_max, n), indexing="ij")
    V, Ve, Vv = V_and_grad(w, e, v)
    worst = np.full(e.shape, -np.inf)
    for de in np.linspace(-E_bar, E_bar, nd):
        for dv in np.linspace(-V_bar, V_bar, nd):
            worst = np.maximum(worst, -Vv * gain * np.tanh(xi(Wa, e - de, v - dv)))
    Vdot_max = Ve * v / X_STAR + np.abs(Vv) * zeta + worst
    # Regional argument: points where V may grow form an inner cluster (small V, around the origin) and an outer
    # cluster (very large states, where the saturated input loses to the quadratic critic). Take the widest gap in
    # V between bad points: {V <= c_low} is the ultimate set, {V <= c_high} a region it attracts.
    edge_min = float(np.concatenate([V[0], V[-1], V[:, 0], V[:, -1]]).min())
    vb = np.unique(np.concatenate([V[Vdot_max >= 0], [0.0, edge_min]]))
    vb = vb[vb <= edge_min]
    i = int(np.argmax(np.diff(vb)))
    c_low, c_high = float(vb[i]), float(vb[i + 1])
    inner, outer = V <= c_low, V < c_high
    ok = c_high > 2 * c_low
    on_rim = np.abs(V - c_high) < 0.02 * c_high
    return dict(c_low=c_low, c_high=c_high, ok=ok,
                e_bound=float(np.abs(e[inner]).max()), v_bound=float(np.abs(v[inner]).max()),
                roa_e=float(np.abs(e[on_rim & (np.abs(v) < 0.05 * v_max)]).min()) if on_rim.any() else 0.0)


def check_c13(p):
    p("\n== Check C13 (note 3 §3): smallest level set {V <= c*} of the learned critic that the closed loop "
      "cannot leave, per axis ==")
    p("   disturbances: |e_tilde| <= E (feature units; position error = 4 E m), |v_tilde| <= V (m/s), "
      "|leader acc| <= zeta")
    def hidden_case(theta_deg, omega):                   # note 2 table, zeta 1 (E30: B_v corrected)
        Br, Bv = ball_bounds(omega, 1.0, 4.0 * np.deg2rad(theta_deg) + NU_BAR)   # |r| = 4 m as in note 2's table
        return f"hidden {theta_deg:.0f} deg, omega {omega:.0f} ({Br:.2f} m, {Bv:.2f} m/s)", Br / X_STAR, Bv
    cases = [("no estimate error", 0.0, 0.0), ("visible, v error 0.8", 0.0, 0.8),
             hidden_case(5, 2), hidden_case(15, 1), hidden_case(15, 2)]
    for j in FOLLOWERS:
        for zeta in (0.1, 0.5, 1.0):
            for name, Eb, Vb in cases:
                r = c13_bound(j, Eb, Vb, zeta)
                status = "bounded (regional)" if r["ok"] else "NOT certified"
                p(f"  follower {j}, zeta={zeta}, {name}: {status}; ultimate formation error per axis <= "
                  f"{X_STAR * r['e_bound']:.2f} m, rel. velocity <= {r['v_bound']:.2f} m/s; "
                  f"region of attraction reaches ~{X_STAR * r['roa_e']:.1f} m (at zero velocity)")
    p("\n  steady formation error from a constant leader acceleration a with exact estimates (linearised "
      "controller): m a / (beta * w_e), per m/s^2 of a:")
    for j, f in FOLLOWERS.items():
        _, Wa = load_axis_networks(j)
        p(f"  follower {j}: {X_STAR * f['mass'] / (f['beta'] * Wa[0]):.2f} m per m/s^2 "
          f"(w_e = {Wa[0]:.4f}, beta/m = {f['beta'] / f['mass']:.2f} m/s^2)")


def check_c13_d60(p):
    """Check C13 for the paper (q 10) and stiff (q 160) controllers, D60; worst-case ball from (N2.5) with the E30
    correction, omega 1.5 (D58), 5 deg direction error at |Delta| = sqrt(18) m."""
    p("Check C13 redone for the stiff controller (D60): per axis, axis-1 networks, regional invariant set of the "
      "learned critic; (N2.5) ball with B_v corrected (E30, 2026-11-30)")
    omega, wbar = 1.5, DIST * np.deg2rad(5.0) + NU_BAR
    for q, label in ((10, "q 10 (paper) "), (160, "q 160 (stiff)")):
        for j in FOLLOWERS:
            weights = ROOT / "results" / "phase3" / "q_trial" / f"weights_f{j}_q{q}.npz"
            for zeta in (0.2, 0.5):
                Br, Bv = ball_bounds(omega, zeta, wbar)
                cases = [("no estimate error", 0.0, 0.0),
                         ("measured hidden errors, zeta 0.5 (0.35 m, 0.45 m/s; q trial)", 0.35 / X_STAR, 0.45),
                         (f"(N2.5) worst-case ball, omega 1.5, 5 deg (B_r, B_v) = ({Br:.2f} m, {Bv:.2f} m/s)",
                          Br / X_STAR, Bv)]
                for name, Eb, Vb in cases:
                    r = c13_bound(j, Eb, Vb, zeta, weights=weights)
                    status = "bounded (regional)" if r["ok"] else "NOT certified"
                    p(f"{label} f{j} zeta {zeta}: {name}: {status}; ultimate formation error per axis <= "
                      f"{X_STAR * r['e_bound']:.2f} m, rel. velocity <= {r['v_bound']:.2f} m/s; "
                      f"region of attraction ~{X_STAR * r['roa_e']:.1f} m")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()

    def p(s=""):
        print(s); buf.write(s + "\n")

    example_lemma1(p); example_two_stage(p); example_bias(p); constants(p); check_c13(p)
    (OUT / "constants.txt").write_text(buf.getvalue(), encoding="utf-8")
    buf2 = io.StringIO()

    def p2(s=""):
        print(s); buf2.write(s + "\n")

    check_c13_d60(p2)
    (ROOT / "results" / "phase3" / "stiff" / "c13.txt").write_text(buf2.getvalue(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
