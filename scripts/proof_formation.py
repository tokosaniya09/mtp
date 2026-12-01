"""Per-component ultimate estimation bounds and the formation check (maths note 5 §7.1, D67). [Derived]

Also Theorem 2' (C1 under a jerk bound, note 5 §5.1, D68) and Proposition 3 (sinusoidal leader acceleration,
note 5 §5.2). Tests: tests/test_proof_formation.py (every bound against direct simulation).

Per axis (Kronecker structure, note 5 §2, so the same numbers bound 3-D norms):
    hidden    exact sup over tau of the scalar L1 kernels of the switched system (stage 1 then stage 2), separately
              for each component (position, velocity, C1: a_hat), with the position reset to 0 at the gap start;
    visible   velocity from (N5.1) with y0 = (0, v_tilde): <= |v_tilde_0| + zeta/lam; position from paper eq. (7),
              r_tilde_dot = -alpha r_tilde + v_tilde (linear in r_tilde), r_tilde_0 = 0: <= sup |v_tilde| / alpha;
    recursion on |v_tilde| (C1: (|v_tilde|, |a_hat|)) at the gap starts, visible intervals >= T.
The resulting (B_r, B_v) are fed into check C13 (phase2_constants.c13_bound) for the paper (q 10) and the stiff
(q 160) controller.

Run:  .\\.venv\\Scripts\\python.exe scripts\\proof_formation.py 3          (bounds, T = 3 s; ~4 min)
      .\\.venv\\Scripts\\python.exe scripts\\proof_formation.py --formation  (bounds -> C13; ~10 min)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
from proof_constants import FOLLOWERS, c1_filter, visible_rate  # noqa: E402
from vsfc.hidden_estimator import third_order_gains  # noqa: E402


def switched_kernels(A1, A2, inputs, tau_c, h=2e-3, horizon=25.0, every=5):
    """Hidden interval of any length: stage 1 (A1) on [0, tau_c), stage 2 (A2) after.

    inputs: {name: (g1, g2)} with g1 / g2 the input vector in stage 1 / stage 2 (None: absent in that stage).
    Returns per component k: 'init' = sup_tau |Phi(tau)| (elementwise, coefficients on |initial state|) and for each
    input sup_tau of the L1 norm of its scalar kernel into component k (so |y_k| <= sum init |y0| + sum gain bound).
    Exact up to the time grid (midpoint rule, step h; sup taken every `every` steps)."""
    n = A1.shape[0]
    n1 = int(round(tau_c / h)); n2 = int(round(horizon / h))
    E2h, E2half = expm(A2 * h), expm(A2 * h / 2)
    out = {"init": np.zeros((n, n)), **{k: np.zeros(n) for k in inputs}}
    # stage 1: y(tau) = Phi1(tau) y0 + int_0^tau e^(A1 (tau - s)) g1 u(s) ds; the kernel depends on tau - s only
    u1 = (np.arange(n1) + 0.5) * h
    K1 = {k: (np.array([expm(A1 * x) @ g[0] for x in u1]) if g[0] is not None and n1 else np.zeros((0, n)))
          for k, g in inputs.items()}
    cumK1 = {k: (np.cumsum(np.abs(K1[k]), axis=0) * h if len(K1[k]) else np.zeros((0, n))) for k in inputs}
    for i in range(0, n1 + 1, every):
        Phi1 = expm(A1 * (i * h))
        out["init"] = np.maximum(out["init"], np.abs(Phi1))
        for k in inputs:
            if i > 0 and len(cumK1[k]):
                out[k] = np.maximum(out[k], cumK1[k][i - 1])
    # stage 2: y(tau) = M (Phi1(tau_c) y0 + sum_s e^(A1 (tau_c - s)) g1 u h) + sum_s e^(A2 (tau - s)) g2 u h
    P1 = expm(A1 * (n1 * h))
    V1 = {k: (K1[k][::-1] if len(K1[k]) else np.zeros((0, n))) for k in inputs}   # e^(A1 (tau_c - s)) g1
    cumK2 = {}
    for k, g in inputs.items():
        if g[1] is None:
            cumK2[k] = None
        else:
            K2 = np.empty((n2, n)); v = E2half @ g[1]
            for i in range(n2):
                K2[i] = v; v = E2h @ v
            cumK2[k] = np.cumsum(np.abs(K2), axis=0) * h
    M = np.eye(n)
    Me = expm(A2 * (every * h))
    for i in range(0, n2, every):
        out["init"] = np.maximum(out["init"], np.abs(M @ P1))
        for k in inputs:
            val = np.abs(V1[k] @ M.T).sum(axis=0) * h if len(V1[k]) else np.zeros(n)
            if cumK2[k] is not None and i > 0:
                val = val + cumK2[k][i - 1]
            out[k] = np.maximum(out[k], val)
        M = Me @ M
    return out


def note2(omega, tau_c):
    """Note 2 estimator, hidden error y = (r_tilde, v_tilde): stage 1 prediction, stage 2 (s + omega)^2."""
    A1 = np.array([[0, 1], [0, 0.]]); A2 = np.array([[-2 * omega, 1], [-omega ** 2, 0]])
    ga = np.array([0, 1.])
    return switched_kernels(A1, A2, {"a": (ga, ga), "w": (None, np.array([-2 * omega, -omega ** 2]))}, tau_c)


def c1(omega, omega_a, lam_f, tau_c):
    """C1 (note 4), hidden error z = (r_tilde, v_tilde, a_hat), zeta only (note 5 §5)."""
    L1, L2, L3 = third_order_gains(omega, omega_a)
    A1 = np.array([[0, 1, 0], [0, 0, -1], [0, 0, -lam_f]])
    A2 = np.array([[-L1, 1, 0], [-L2, 0, -1], [L3, 0, 0]])
    ga = np.array([0, 1, 0.])
    return switched_kernels(A1, A2, {"a": (ga, ga), "w": (None, np.array([-L1, -L2, L3]))}, tau_c)


def c1_jerk(omega, omega_a, lam_f, tau_c):
    """C1 under a jerk bound (Theorem 2', note 5 §5.1): hidden error z' = (r_tilde, v_tilde, a_tilde), a_tilde =
    a_i - a_hat. Stage 1: r' = v, v' = a_tilde, a_tilde' = -lam_f a_tilde + (a_i_dot + lam_f a_i) (input 'j1',
    bound J + lam_f zeta). Stage 2: r' = -L1 (r + w) + v, v' = a_tilde - L2 (r + w), a_tilde' = a_i_dot - L3 (r + w)
    (input 'j2', bound J; no zeta)."""
    L1, L2, L3 = third_order_gains(omega, omega_a)
    A1 = np.array([[0, 1, 0], [0, 0, 1], [0, 0, -lam_f]])
    A2 = np.array([[-L1, 1, 0], [-L2, 0, 1], [-L3, 0, 0]])
    gj = np.array([0, 0, 1.])
    return switched_kernels(A1, A2, {"j1": (gj, None), "j2": (None, gj), "w": (None, np.array([-L1, -L2, -L3]))},
                            tau_c)


def ultimate_c1_jerk(K, lam, alpha, zeta, J, lam_f, wbar, T, omega_v):
    """Theorem 2' recursion on (|v_tilde|, |a_tilde|) at the gap starts (note 5 §5.1). Visible: base observer
    (N5.1) for v_tilde from (0, v_tilde_0); filter (N4.1) error (e_b, a_tilde), e_b reset to 0 at re-acquisition:
    |a_tilde(T)| <= (1 + omega_v T) e^(-omega_v T) |a_tilde_0| + (2 / omega_v) J (exact, double pole)."""
    e = np.exp(-lam * T); ef = (1 + omega_v * T) * np.exp(-omega_v * T)
    Mh = np.array([[K["init"][1, 1], K["init"][1, 2]], [K["init"][2, 1], K["init"][2, 2]]])
    drive = lambda c: K["j1"][c] * (J + lam_f * zeta) + K["j2"][c] * J + K["w"][c] * wbar
    bh = np.array([drive(1), drive(2)])
    P = np.diag([e, ef]) @ Mh
    rho = max(abs(np.linalg.eigvals(P)))
    if rho >= 1:
        return None
    c = np.diag([e, ef]) @ bh + np.array([zeta / lam, 2 * J / omega_v])
    x = np.linalg.solve(np.eye(2) - P, c)
    sv = Mh @ x + bh
    Rh = K["init"][0, 1] * x[0] + K["init"][0, 2] * x[1] + drive(0)
    Vvis = sv[0] + zeta / lam
    return dict(Br=max(Rh, Vvis / alpha), Bv=max(sv[0], Vvis), V0=x[0], A0=x[1], rho=rho,
                T_min=t_min_c1_jerk(K, lam, omega_v))


def t_min_c1_jerk(K, lam, omega_v):
    """Smallest visible time T with spectral radius of the recursion matrix < 1."""
    Mh = np.array([[K["init"][1, 1], K["init"][1, 2]], [K["init"][2, 1], K["init"][2, 2]]])
    rho = lambda T: max(abs(np.linalg.eigvals(np.diag([np.exp(-lam * T),
                                                         (1 + omega_v * T) * np.exp(-omega_v * T)]) @ Mh)))
    if rho(0.0) < 1:
        return 0.0
    lo, hi = 0.0, 50.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if rho(mid) < 1 else (mid, hi)
    return hi


def ultimate_note2(K, lam, alpha, zeta, wbar, T):
    Rh = lambda V0: K["init"][0, 1] * V0 + K["a"][0] * zeta + K["w"][0] * wbar
    Vh = lambda V0: K["init"][1, 1] * V0 + K["a"][1] * zeta + K["w"][1] * wbar
    rho = np.exp(-lam * T) * K["init"][1, 1]
    if rho >= 1:
        return None
    V0 = (np.exp(-lam * T) * (K["a"][1] * zeta + K["w"][1] * wbar) + zeta / lam) / (1 - rho)
    Vvis = Vh(V0) + zeta / lam
    return dict(Br=max(Rh(V0), Vvis / alpha), Bv=max(Vh(V0), Vvis), V0=V0, rho=rho)


def ultimate_c1(K, lam, alpha, zeta, wbar, T, omega_v):
    f = c1_filter(omega_v)
    e = np.exp(-lam * T); ef = f["c_f"] * np.exp(-f["sigma"] * T)
    Mh = np.array([[K["init"][1, 1], K["init"][1, 2]], [K["init"][2, 1], K["init"][2, 2]]])
    bh = np.array([K["a"][1] * zeta + K["w"][1] * wbar, K["a"][2] * zeta + K["w"][2] * wbar])
    P = np.diag([e, ef]) @ Mh
    rho = max(abs(np.linalg.eigvals(P)))
    if rho >= 1:
        return None
    c = np.diag([e, ef]) @ bh + np.array([zeta / lam, f["g_f"] * zeta])
    x = np.linalg.solve(np.eye(2) - P, c)
    sv = Mh @ x + bh
    Rh = K["init"][0, 1] * x[0] + K["init"][0, 2] * x[1] + K["a"][0] * zeta + K["w"][0] * wbar
    Vvis = sv[0] + zeta / lam
    return dict(Br=max(Rh, Vvis / alpha), Bv=max(sv[0], Vvis), V0=x[0], A0=x[1], rho=rho)


def sinusoid_gains(nu, omega=1.5, omega_a=None):
    """Proposition 3 (note 5 §5.2): steady-state stage-2 error amplitudes (|r_tilde| m, |v_tilde| m/s) per m/s^2 of a
    leader acceleration a_i = sin(nu t) (each axis; by superposition a sum of sinusoids gives at most the sum).
    note 2 (omega_a None): r' = -2 omega r + v, v' = a - omega^2 r  ->  H_r = 1/d, H_v = (s + 2 omega)/d,
    d = (s + omega)^2.  C1 (N4.3): H_r = s/d3, H_v = s (s + L1)/d3, d3 = (s + omega)^2 (s + omega_a)."""
    s = 1j * nu
    if omega_a is None:
        d = (s + omega) ** 2
        return abs(1 / d), abs((s + 2 * omega) / d)
    L1, _, _ = third_order_gains(omega, omega_a)
    d = (s + omega) ** 2 * (s + omega_a)
    return abs(s / d), abs(s * (s + L1) / d)


J_PER_ZETA = 0.94      # [Example] scenario A leaders: J <= zeta * 0.94 rad/s (note 4 §1)
CASES = ((0.2, 0.90, 1.41), (0.5, 0.57, 1.04))   # (zeta, tau_c note 2 (N2.8), tau_c C1 jerk rule), omega 1.5


def all_bounds(T=3.0, omega=1.5, omega_a=0.75, fade=0.2, omega_v=2.0, w_bars=(0.0, 0.47)):
    """Yield (zeta, follower, w_bar, estimator, bound dict) for note 2, C1 (zeta only) and C1 (jerk, Theorem 2')."""
    for zeta, tc2, tc1 in CASES:
        K2 = note2(omega, tc2); K1 = c1(omega, omega_a, fade, tc1); KJ = c1_jerk(omega, omega_a, fade, tc1)
        J = J_PER_ZETA * zeta
        for j, g in FOLLOWERS.items():
            lam = visible_rate(g["alpha"], g["kappa"])
            for wbar in w_bars:
                yield zeta, j, wbar, "note2", ultimate_note2(K2, lam, g["alpha"], zeta, wbar, T)
                yield zeta, j, wbar, "C1", ultimate_c1(K1, lam, g["alpha"], zeta, wbar, T, omega_v)
                yield zeta, j, wbar, "C1-J", ultimate_c1_jerk(KJ, lam, g["alpha"], zeta, J, fade, wbar, T, omega_v)


SIGMA_W = float(np.sqrt(18.0) * np.deg2rad(5.0) / np.sqrt(2.0))   # per-axis UWB noise (m), as (N2.8) / D55
T_S = 0.05
W_WORST = 5.24 * np.deg2rad(11.0) + 0.2 + 1.0 * T_S              # note 5 §6, 2 sigma (D69): 1.26 m
W_RESIDUAL = 5.24 * np.deg2rad(1.0)                               # typical: leftover bias only (Prop. 4), 0.09 m
K_SIGMA = 3.0                                                     # typical: 3 sigma per axis of the filtered noise


def noise_rms(A, B, sigma_w=SIGMA_W, T_s=T_S):
    """Per-axis stationary RMS of each error component from held white UWB noise (as hidden_estimator
    .third_order_noise_rms), for any stage-2 matrix A and noise input vector B."""
    from scipy.linalg import solve_continuous_lyapunov
    P = solve_continuous_lyapunov(A, -np.outer(B, B))
    return sigma_w * np.sqrt(T_s * np.diag(P))


def typical_bounds(T=3.0, omega=1.5, omega_a=0.75, fade=0.2, omega_v=2.0):
    """D69 typical-noise version: deterministic bound with w_bar = W_RESIDUAL plus K_SIGMA x stationary RMS of the
    stage-2 noise response (per axis). Not a worst-case bound: a 3-sigma envelope of a Gaussian response."""
    L1, L2, L3 = third_order_gains(omega, omega_a)
    rms2 = noise_rms(np.array([[-2 * omega, 1], [-omega ** 2, 0]]), np.array([-2 * omega, -omega ** 2]))
    rms1 = noise_rms(np.array([[-L1, 1, 0], [-L2, 0, 1], [-L3, 0, 0]]), np.array([-L1, -L2, -L3]))
    for zeta, j, wbar, name, r in all_bounds(T, omega, omega_a, fade, omega_v, w_bars=(W_RESIDUAL,)):
        if r is None:
            yield zeta, j, "typical", name, None
            continue
        rms = rms2 if name == "note2" else rms1
        yield zeta, j, "typical", name, dict(r, Br=r["Br"] + K_SIGMA * rms[0], Bv=r["Bv"] + K_SIGMA * rms[1])


def formation_check(**kw):
    """Feed each per-component bound into check C13, paper (q 10) and stiff (q 160) controller: worst case at
    2 sigma (W_WORST) and the typical-noise version (D69)."""
    from phase2_constants import X_STAR, c13_bound
    rows = [(z, j, f"worst {W_WORST:.2f}", n, r) for z, j, _, n, r in all_bounds(w_bars=(W_WORST,), **kw)]
    rows += list(typical_bounds(**kw))
    for zeta, j, label, name, r in rows:
        for q in (10, 160):
            if r is None:
                print(f"zeta {zeta} f{j} {label} {name:5s} no bound (rho >= 1) q{q}", flush=True)
                continue
            w = ROOT / "results" / "phase3" / "q_trial" / f"weights_f{j}_q{q}.npz"
            c = c13_bound(j, r["Br"] / X_STAR, r["Bv"], zeta, weights=w)
            s = f"certified, formation <= {X_STAR * c['e_bound']:.2f} m/axis" if c["ok"] else "not certified"
            print(f"zeta {zeta} f{j} {label} {name:5s} ({r['Br']:.2f} m, {r['Bv']:.2f} m/s) q{q}: {s}", flush=True)


if __name__ == "__main__":
    if "--formation" in sys.argv:
        formation_check()
        sys.exit(0)
    T = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0   # visible interval (A5: 3 s)
    print(f"visible interval T = {T} s; Br, Bv = per-component (per-axis and 3-D) ultimate bounds, all time; "
          f"C1-J: Theorem 2' with J = {J_PER_ZETA} zeta")
    for zeta, j, wbar, name, r in all_bounds(T=T, w_bars=(0.0, 0.47, 1.26)):
        s = "none (rho >= 1)" if r is None else (f"Br {r['Br']:.2f} m  Bv {r['Bv']:.2f} m/s  rho {r['rho']:.3f}"
                                                 + (f"  T_min {r['T_min']:.2f} s" if "T_min" in r else ""))
        print(f"zeta {zeta} f{j} w_bar {wbar:.2f} {name:5s}: {s}")
