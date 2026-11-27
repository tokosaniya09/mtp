"""Phase 2 component 7: closed-loop runs with the learned controller (scenario A, D50, D51).

Runs the full cascade (plant (1), learned outer and attitude policies from Phase 1) with the switched estimator
(note 2), UWB range + biased direction (eqs. (8)-(9)) and a gap schedule, for several estimator variants, and
writes per-run .npz, a summary table and a diagnostic figure.

Methods: ours (two-stage + bias calibration), no_calib, predict (camera-only prediction), frozen (estimate held),
always (ours with full visibility: the reference for the extra formation error, D50).

Run (PowerShell), one follower per process, in the background for long runs:
    .\\.venv\\Scripts\\python.exe scripts\\run_phase2.py --follower 2 --out gap5_f2
Writes results/phase2/<out>/{<method>.npz, summary.csv, summary.txt, errors.png}
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402
import numpy as np                                             # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_outer_loop import build_problem                    # noqa: E402
from vsfc.config import load_case_study                       # noqa: E402
from vsfc.controllers.cascade import CascadeController        # noqa: E402
from vsfc.controllers.thrust_mapping import ReferenceGenerator  # noqa: E402
from vsfc.hidden_estimator import TwoStageHiddenEstimator, switch_time  # noqa: E402
from vsfc.observer import AdaptiveVelocityObserver            # noqa: E402
from vsfc.rl.offpolicy_irl import policy                      # noqa: E402
from vsfc.sim.cascade import CascadeSystem                    # noqa: E402
from vsfc.sim.inner_loop import build_inner_problem           # noqa: E402
from vsfc.sim.leaders import ManoeuvringLeader                # noqa: E402
from vsfc.sim.phase2 import simulate_phase2                   # noqa: E402
from vsfc.sim.visibility import AlwaysVisible, GapSchedule    # noqa: E402
from vsfc.switched_estimator import SwitchedEstimator         # noqa: E402
from vsfc.uwb import UWBSensor                                # noqa: E402

METHODS = {"ours": ("two_stage", True), "no_calib": ("two_stage", False), "predict": ("predict", True),
           "frozen": ("frozen", True), "always": ("two_stage", True)}
# validated categorical slots 1-5 (light), dataviz palette; colour follows the method, never its rank
COLORS = {"ours": "#2a78d6", "no_calib": "#eb6834", "predict": "#1baf7a", "frozen": "#eda100", "always": "#e87ba4"}
STYLES = {"ours": "-", "no_calib": "--", "predict": "-.", "frozen": ":", "always": (0, (1, 1))}
INK, MUTED, GRID, SHADE = "#2b2b2a", "#6b6a64", "#e6e5e0", "#f0efec"


def build(args, method, case, fol):
    lo_po = build_problem(case, fol)
    wo = np.load(ROOT / "results" / "phase1_5" / f"weights_f{fol.id}.npz")
    pi_ = build_inner_problem(fol, case.learning_inner.critic_degrees, case.learning_inner.actor_degrees)
    wi = np.load(ROOT / "results" / "phase1_6" / "weights_att_A.npz")
    ctrl = CascadeController(lambda d: policy(lo_po, wo["W_a"], d), lambda xe: policy(pi_, wi["W_a"], xe),
                             ReferenceGenerator.from_case_study(case, fol, dt=args.h))
    w_bar = np.linalg.norm(fol.delta) * np.deg2rad(args.design_angle_deg) + args.range_sigma
    hid = TwoStageHiddenEstimator(fol.x_star, fol.s_star, fol.mass, case.g, omega=args.omega,
                                  tau_c=switch_time(args.omega, args.zeta, w_bar))
    mode, calib = METHODS[method]
    est = SwitchedEstimator(AdaptiveVelocityObserver.from_config(fol, case.g), hid, fol.s_star,
                            hidden_mode=mode, calibrate=calib)
    uwb = UWBSensor(range_sigma=args.range_sigma, dir_sigma=np.deg2rad(args.dir_sigma_deg),
                    bias=np.deg2rad([0.0, 0.0, args.bias_deg]), rate_hz=args.uwb_hz, seed=args.seed + 1000)
    vis = AlwaysVisible() if method == "always" else GapSchedule(args.t_first, args.t_hidden, args.t_visible,
                                                                  args.n_gaps)
    return ctrl, est, uwb, vis, hid.tau_c


def summarise(tr, ref):
    hidden = ~tr.visible
    row = {"est_pos_max_hidden": tr.est_pos_error[hidden].max() if hidden.any() else 0.0,
           "est_pos_mean_hidden": tr.est_pos_error[hidden].mean() if hidden.any() else 0.0,
           "est_vel_max_hidden": tr.est_vel_error[hidden].max() if hidden.any() else 0.0,
           "form_max": tr.formation_error.max(), "form_rms": float(np.sqrt(np.mean(tr.formation_error ** 2)))}
    if ref is not None:
        row["extra_form_max"] = row["form_max"] - ref.formation_error.max()
        row["extra_form_rms"] = row["form_rms"] - float(np.sqrt(np.mean(ref.formation_error ** 2)))
    return row


def figure(runs, args, path):
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
    for ax, key, ylab in ((axes[0], "est_pos_error", "estimation error (m)"),
                          (axes[1], "formation_error", "formation error (m)")):
        for a, b in GapSchedule(args.t_first, args.t_hidden, args.t_visible, args.n_gaps).hidden:
            ax.axvspan(a, b, color=SHADE, linewidth=0)
        for m, tr in runs.items():
            if key == "est_pos_error" and m == "always":
                continue
            ax.plot(tr.t, getattr(tr, key), color=COLORS[m], linestyle=STYLES[m], linewidth=1.6, label=m)
        ax.set_ylabel(ylab, color=INK, fontsize=9)
        ax.grid(True, color=GRID, linewidth=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
    axes[0].legend(loc="upper right", fontsize=8, frameon=False, ncol=5)
    axes[1].legend(loc="upper right", fontsize=8, frameon=False, ncol=5)
    axes[0].set_title(f"follower {args.follower}: shaded = leader hidden; zeta = {args.zeta} m/s^2, UWB direction "
                      f"{args.dir_sigma_deg} deg noise + {args.bias_deg} deg bias", fontsize=9, color=INK, loc="left")
    axes[1].set_xlabel("time (s)", color=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--follower", type=int, default=2)
    ap.add_argument("--methods", default="always,ours,no_calib,predict,frozen")
    ap.add_argument("--zeta", type=float, default=0.2, help="leader acceleration bound, m/s^2 (D50)")
    ap.add_argument("--t-first", type=float, default=8.0)
    ap.add_argument("--t-hidden", type=float, default=5.0)
    ap.add_argument("--t-visible", type=float, default=3.0)
    ap.add_argument("--n-gaps", type=int, default=4)
    ap.add_argument("--T", type=float, default=50.0)
    ap.add_argument("--h", type=float, default=1e-3)
    ap.add_argument("--range-sigma", type=float, default=0.10)
    ap.add_argument("--dir-sigma-deg", type=float, default=5.0)
    ap.add_argument("--bias-deg", type=float, default=5.0)
    ap.add_argument("--design-angle-deg", type=float, default=5.0, help="direction accuracy assumed for tau_c")
    ap.add_argument("--uwb-hz", type=float, default=20.0)
    ap.add_argument("--omega", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="gap5_f2")
    args = ap.parse_args(argv)

    case = load_case_study()
    fol = next(f for f in case.followers if f.id == args.follower)
    leader = ManoeuvringLeader.random(case.leader.p0, case.leader.velocity, args.zeta, seed=args.seed)
    system = CascadeSystem.from_case_study(case, fol, leader=leader)
    x0 = system.initial_state(np.zeros(3), np.zeros(3), np.zeros(3))      # start in formation, level
    out = ROOT / "results" / "phase2" / args.out
    out.mkdir(parents=True, exist_ok=True)
    methods = [m.strip() for m in args.methods.split(",")]
    runs, tau_c = {}, None
    for m in methods:
        ctrl, est, uwb, vis, tau_c = build(args, m, case, fol)
        t0 = time.time()
        runs[m] = simulate_phase2(system, ctrl, est, vis, uwb, x0, args.T, args.h)
        runs[m].save(out / f"{m}.npz")
        print(f"  {m}: {time.time() - t0:.0f} s", flush=True)
    ref = runs.get("always")
    rows = []
    for m, tr in runs.items():
        rows.append({"method": m, **{k: round(float(v), 4) for k, v in summarise(tr, ref).items()}})
    keys = list(rows[0].keys()) + [k for r in rows for k in r if k not in rows[0]]
    keys = list(dict.fromkeys(keys))
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    lines = [f"follower {args.follower}, {vars(args)}", f"tau_c = {tau_c:.2f} s", ""]
    lines += [" | ".join(f"{k}={r.get(k, '')}" for k in keys) for r in rows]
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    figure(runs, args, out / "errors.png")
    print(f"saved {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
