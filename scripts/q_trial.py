"""Phase 3, stiffer-controller experiment (D50 option (b)), step 1: Q trial.

[Eng] Retrain the outer-loop (visual-servoing) controller with the paper's Alg. 3, eqs. (27)-(29), on the same
off-policy data (results/phase1_5/data_f<j>.npz), the same bases (D25) and the K0 initial actor, changing only the
state weight Q = q I6 (paper: q = 10, R = 8 I3; Sec. VI). For each q:
  1. LQR limit (train_outer_loop.lqr_reference): per-axis gains [k_e, k_v] of mu = -(k_e e + k_v v_hat);
  2. Alg. 3 training; learned linear gains vs the LQR limit;
  3. steady lag of the learned controller (small-signal, per axis): constant leader acceleration a needs mu = m a,
     so x* e = x* m a / k_e  -> lag_acc = x* m / k_e  (m per m/s^2; note 3 §3.3 gives 4.65 for f2 at q = 10);
     a velocity-estimate error dv shifts the equilibrium by x* e = x* k_v dv / k_e -> lag_vel = x* k_v / k_e (m per m/s);
  4. two short closed-loop flights with a faster manoeuvring leader (zeta_fly = 0.5 m/s^2, seeded): 'always'
     (leader always visible) and 'ours' (scenario A, 4 gaps of 5 s, omega and tau_c at the run_phase2 defaults, D58);
     formation error, extra formation error, saturation of mu, smoothness (D57).
The inner (attitude) loop, the observer and the estimator are unchanged.

Run (PowerShell):  .\\.venv\\Scripts\\python.exe scripts\\q_trial.py
Output: results/phase3/q_trial/summary.txt, weights_f<j>_q<q>.npz
"""

from __future__ import annotations

import dataclasses
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "results" / "phase3" / "q_trial"
Q_VALUES = (10.0, 40.0, 160.0, 640.0)
FOLLOWERS = (2, 3)
ZETA_FLY = 0.5          # m/s^2, faster leader than the main results (0.2)
T_FLY = 40.0            # s: first gap at 8 s, 4 gaps of 5 s with 3 s visible between -> last gap ends at 37 s
SEED = 0
SAT_LEVEL = 0.9         # fraction of beta counted as saturated


def follower_with_q(fol, q: float):
    return dataclasses.replace(fol, Q=q * np.eye(6))


def train_one(follower_id: int, q: float):
    """LQR limit + Alg. 3 training for one (follower, q). Returns a dict and saves the weights."""
    from train_outer_loop import build_problem, initial_actor_from_gain, load_data, lqr_reference
    from vsfc.config import load_case_study
    from vsfc.rl.offpolicy_irl import train

    case = load_case_study()
    fol = follower_with_q(next(f for f in case.followers if f.id == follower_id), q)
    lo = case.learning_outer
    prob = build_problem(case, fol)
    _, K = lqr_reference(fol)
    res = train(load_data(follower_id), prob, initial_actor_from_gain(prob, lo.data.k_e, lo.data.k_v),
                tol=fol.tol_vs, max_iter=lo.max_iter)
    k_lqr = np.array([[K[k, k], K[k, k + 3]] for k in range(3)])
    k_lrn = res.W_a[:, :2] * prob.bound
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"weights_f{follower_id}_q{q:g}.npz", w_c=res.w_c, W_a=res.W_a, q=q)
    ke, kv = k_lrn[:, 0].mean(), k_lrn[:, 1].mean()
    return {"follower": follower_id, "q": q, "converged": res.converged, "iterations": res.iterations,
            "k_e": ke, "k_v": kv, "k_e_lqr": k_lqr[:, 0].mean(), "k_v_lqr": k_lqr[:, 1].mean(),
            "lin_rel_err": float(np.max(np.linalg.norm(k_lrn - k_lqr, axis=1) / np.linalg.norm(k_lqr, axis=1))),
            "lag_acc": fol.x_star * fol.mass / ke, "lag_vel": fol.x_star * kv / ke}


def fly(job):
    """Closed loop with the q-controller: 'always' and 'ours' (scenario A, 5 s gaps). Returns a dict."""
    import run_phase2 as rp
    from train_outer_loop import build_problem
    from vsfc.config import load_case_study
    from vsfc.controllers.cascade import CascadeController
    from vsfc.controllers.thrust_mapping import ReferenceGenerator
    from vsfc.rl.offpolicy_irl import policy
    from vsfc.sim.inner_loop import build_inner_problem
    from vsfc.sim.phase2 import simulate_phase2

    follower_id, q = job
    case = load_case_study()
    args = rp.make_parser().parse_args(["--scenario", "A", "--t-hidden", "5", "--follower", str(follower_id),
                                        "--seed", str(SEED), "--zeta", str(ZETA_FLY), "--T", str(T_FLY)])
    fol, scen, leader, system = rp.setup(args, case)
    W_a = np.load(OUT / f"weights_f{follower_id}_q{q:g}.npz")["W_a"]
    lo_po = build_problem(case, fol)                               # actor basis and bound only; Q not used here
    pi_ = build_inner_problem(fol, case.learning_inner.critic_degrees, case.learning_inner.actor_degrees)
    wi = np.load(ROOT / "results" / "phase1_6" / "weights_att_A.npz")
    x0 = system.initial_state(np.zeros(3), np.zeros(3), np.zeros(3))
    runs = {}
    for method in ("always", "ours"):
        _, est, uwb, vis, tau_c = rp.build(args, method, case, fol, scen)
        ctrl = CascadeController(lambda d: policy(lo_po, W_a, d), lambda xe: policy(pi_, wi["W_a"], xe),
                                 ReferenceGenerator.from_case_study(case, fol, dt=args.h))
        runs[method] = simulate_phase2(system, ctrl, est, vis, uwb, x0, T_FLY, args.h)
    al, ours = runs["always"], runs["ours"]
    row = rp.summarise(ours, al)
    whole = np.ones_like(al.visible)
    sm_al = rp.smoothness(al, None, whole)
    return {"follower": follower_id, "q": q, "tau_c": tau_c,
            "form_max_always": float(al.formation_error.max()),
            "form_rms_always": float(np.sqrt(np.mean(al.formation_error ** 2))),
            "sat_always": float(np.mean(np.any(np.abs(al.mu) >= SAT_LEVEL * fol.beta, axis=1))),
            "sat_ours": float(np.mean(np.any(np.abs(ours.mu) >= SAT_LEVEL * fol.beta, axis=1))),
            "mu_max_ours": float(np.abs(ours.mu).max()),
            "body_rate_rms_always": sm_al["body_rate_rms_hidden"],
            **{k: float(v) for k, v in row.items()}}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(f, q) for f in FOLLOWERS for q in Q_VALUES]
    with Pool(min(7, len(jobs))) as pool:
        trained = pool.starmap(train_one, jobs)
        flown = pool.map(fly, jobs)
    lines = [f"Q trial (D50 (b)): outer loop retrained with Alg. 3, Q = q I6, R = 8 I3; flights: zeta_fly = {ZETA_FLY} "
             f"m/s^2, seed {SEED}, T = {T_FLY} s, scenario A 5 s gaps for 'ours'", "",
             "training and small-signal lag (gains averaged over the 3 axes; lag_acc m per m/s^2, lag_vel m per m/s):"]
    for t in trained:
        lines.append(f"f{t['follower']} q {t['q']:5g}: converged {t['converged']} ({t['iterations']} it)  "
                     f"k_e {t['k_e']:.3f} (LQR {t['k_e_lqr']:.3f})  k_v {t['k_v']:.3f} (LQR {t['k_v_lqr']:.3f})  "
                     f"max rel. err {t['lin_rel_err']:.1%}  lag_acc {t['lag_acc']:.2f}  lag_vel {t['lag_vel']:.2f}")
    lines += ["", "flights (form = formation error m; extra = ours minus always; sat = fraction of steps with "
              f"|mu_k| >= {SAT_LEVEL} beta; body rate RMS rad/s):"]
    for r in flown:
        lines.append(f"f{r['follower']} q {r['q']:5g}: always form max {r['form_max_always']:.3f} rms "
                     f"{r['form_rms_always']:.3f}  |  ours est max {r['est_pos_max_hidden']:.3f} vel max "
                     f"{r['est_vel_max_hidden']:.3f} extra form max {r['extra_form_max']:.3f}  |  sat always "
                     f"{r['sat_always']:.3f} ours {r['sat_ours']:.3f} (mu max {r['mu_max_ours']:.2f} N)  |  body rate "
                     f"always {r['body_rate_rms_always']:.4f} ours hidden {r.get('body_rate_rms_hidden', float('nan')):.4f}"
                     f"  mu rate ours hidden {r.get('mu_rate_rms_hidden', float('nan')):.2f}")
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
