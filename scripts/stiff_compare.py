"""Phase 3, stiffer-controller experiment (D50 option (b), D60): paper controller vs stiff controller (q = 160).

[Eng] For each (scenario, follower, seed) and each outer-loop controller -- 'paper' (Q = 10 I6, results/phase1_5)
and 'stiff' (Q = 160 I6, results/phase3/q_trial, retrained with Alg. 3; run scripts/q_trial.py first) -- four runs:
'always' (leader always visible; reference for the extra formation error), 'ours', 'predict', 'frozen'.
Faster leader than the main results: zeta = 0.5 m/s^2 (seeded manoeuvres). Scenarios A2 / A5 (4 gaps of 2 s / 5 s).
Estimator at the run_phase2 defaults (omega 1.5, D58; tau_c (N2.8), D55). Metrics as run_phase2.summarise (incl. the
D57 smoothness measures) plus the always-visible formation error itself.

Run (PowerShell):
    .\\.venv\\Scripts\\python.exe scripts\\stiff_compare.py --workers 7
    .\\.venv\\Scripts\\python.exe scripts\\stiff_compare.py --aggregate
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "results" / "phase3" / "stiff"
ZETA = 0.5
STIFF_Q = 160
SCENARIO_ARGS = {"A2": ["--scenario", "A", "--t-hidden", "2"], "A5": ["--scenario", "A", "--t-hidden", "5"]}
METHODS = ("ours", "predict", "frozen")


def weights_path(controller: str, follower: int) -> Path:
    if controller == "paper":
        return ROOT / "results" / "phase1_5" / f"weights_f{follower}.npz"
    return ROOT / "results" / "phase3" / "q_trial" / f"weights_f{follower}_q{STIFF_Q}.npz"


def _simulate(simulate_phase2, *a):
    """(trajectory, None), or (None, message) if the run leaves the camera model's domain (the leader's marker at
    or behind the follower's image plane: formation lost); [Eng] D60, E28."""
    try:
        return simulate_phase2(*a), None
    except ValueError as exc:
        return None, str(exc)


def run_job(job):
    import run_phase2 as rp
    from vsfc.config import load_case_study
    from vsfc.sim.phase2 import simulate_phase2

    key, follower, seed, T = job
    path = OUT / "jobs" / f"{key}_f{follower}_s{seed}.csv"
    if path.exists():
        return path
    t0 = time.time()
    case = load_case_study()
    rows = []
    for controller in ("paper", "stiff"):
        argv = SCENARIO_ARGS[key] + ["--follower", str(follower), "--seed", str(seed), "--zeta", str(ZETA),
                                     "--T", str(T), "--outer-weights", str(weights_path(controller, follower))]
        args = rp.make_parser().parse_args(argv)
        fol, scen, leader, system = rp.setup(args, case)
        x0 = system.initial_state(np.zeros(3), np.zeros(3), np.zeros(3))
        ctrl, est, uwb, vis, _ = rp.build(args, "always", case, fol, scen)
        ref, ref_fail = _simulate(simulate_phase2, system, ctrl, est, vis, uwb, x0, T, args.h)
        for method in METHODS:
            ctrl, est, uwb, vis, tau_c = rp.build(args, method, case, fol, scen)
            tr, fail = (None, "reference diverged") if ref is None else                 _simulate(simulate_phase2, system, ctrl, est, vis, uwb, x0, T, args.h)
            base = {"scenario": key, "follower": follower, "seed": seed, "controller": controller,
                    "method": method, "tau_c": tau_c, "omega": args.omega, "diverged": int(tr is None),
                    "failure": fail or ref_fail or ""}
            if tr is None:
                rows.append(base)
                print(f"DIVERGED {key} f{follower} s{seed} {controller} {method}: {base['failure']}", flush=True)
                continue
            row = rp.summarise(tr, ref)
            rows.append({**base, "form_max_always": float(ref.formation_error.max()),
                         "form_rms_always": float(np.sqrt(np.mean(ref.formation_error ** 2))),
                         "mu_max": float(np.abs(tr.mu).max()), **{k: float(v) for k, v in row.items()}})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        fields = list(max(rows, key=len).keys())
        w = csv.DictWriter(f, fieldnames=fields, restval="nan")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)
    print(f"done {path.name} in {time.time() - t0:.0f} s", flush=True)
    return path


def aggregate() -> None:
    rows = []
    for p in sorted((OUT / "jobs").glob("*.csv")):
        with open(p, encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    if not rows:
        print("no finished jobs")
        return
    groups = {}
    for r in rows:
        groups.setdefault((r["scenario"], int(r["follower"]), r["controller"], r["method"]), []).append(r)
    order = {m: k for k, m in enumerate(METHODS)}
    keys = sorted(groups, key=lambda g: (g[0], g[1], g[2] != "paper", order[g[3]]))
    cols = ("form_max_always", "est_pos_max_hidden", "est_vel_max_hidden", "extra_form_max", "extra_form_rms",
            "body_rate_rms_hidden", "mu_rate_rms_hidden", "mu_max")
    table = []
    for g in keys:
        rs = groups[g]
        ok = [r for r in rs if int(r.get("diverged", 0) or 0) == 0]
        e = {"scenario": g[0], "follower": g[1], "controller": g[2], "method": g[3], "n_seeds": len(rs),
             "n_diverged": len(rs) - len(ok)}
        for c in cols:
            v = np.array([float(r[c]) for r in ok]) if ok else np.array([np.nan])
            e[f"{c}_median"], e[f"{c}_max"] = float(np.median(v)), float(v.max())
        table.append(e)
    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()} for e in table)
    lines = [f"stiff-controller comparison (D60): zeta {ZETA} m/s^2; median [max] over seeds; always = formation "
             "error max with the leader always visible (m); est / vel = estimation error max while hidden (m, m/s); "
             "extra = extra formation error max (m); body = body rate RMS while hidden (rad/s); mu_max (N); statistics over "
             "the runs that did not diverge (DIVERGED k = formation lost in k seeds)", ""]
    for e in table:
        lines.append(f"{e['scenario']} f{e['follower']} {e['controller']:5s} {e['method']:7s} n={e['n_seeds']}"
                     f"{' DIVERGED ' + str(e['n_diverged']) if e['n_diverged'] else ''}: "
                     f"always {e['form_max_always_median']:.3f}  est {e['est_pos_max_hidden_median']:.3f} "
                     f"[{e['est_pos_max_hidden_max']:.3f}]  vel {e['est_vel_max_hidden_median']:.3f}  "
                     f"extra {e['extra_form_max_median']:.3f} [{e['extra_form_max_max']:.3f}]  "
                     f"body {e['body_rate_rms_hidden_median']:.4f}  mu_max {e['mu_max_max']:.2f}")
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default="A2,A5")
    ap.add_argument("--followers", default="2,3")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--T", type=float, default=50.0)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args(argv)
    if a.aggregate:
        aggregate()
        return 0
    for f in a.followers.split(","):
        for c in ("paper", "stiff"):
            if not weights_path(c, int(f)).exists():
                raise SystemExit(f"missing {weights_path(c, int(f))}: run scripts/q_trial.py first")
    jobs = [(k, int(f), int(s), a.T) for k in a.scenarios.split(",") for f in a.followers.split(",")
            for s in a.seeds.split(",")]
    print(f"{len(jobs)} jobs x 8 runs, {a.workers} workers -> {OUT.relative_to(ROOT)}", flush=True)
    with Pool(a.workers) as pool:
        for _ in pool.imap_unordered(run_job, jobs):
            pass
    aggregate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
