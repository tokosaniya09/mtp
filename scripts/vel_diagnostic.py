"""Phase 3, velocity-error diagnostic: which source sets the velocity-estimate error while the leader is hidden?

[Eng] Decides between improving the velocity estimate (option C1, leader-acceleration model) and going straight to
the final statistics. Maths note 2 (N2.3), (N2.5): while hidden, the velocity error comes from (i) the error already
present when the gap starts (inherited from the base observer), (ii) the leader's unknown acceleration (stage-1 drift
zeta tau, stage-2 term 0.736 zeta / omega) and (iii) UWB noise through L2 = omega^2. The follower's own acceleration
(IMU) is already used exactly (true thrust vector), so it is not a source.

Variants (scenario A5 = 4 gaps of 5 s; followers 2 and 3; seeds 0-4; paper controller; omega 1.5):
    default    zeta 0.5, UWB as default (range 0.1 m, direction 5 deg noise + 5 deg bias)
    noisefree  zeta 0.5, UWB without noise or bias                         -> removes (iii)
    lowzeta    zeta 0.02, UWB as default                                    -> removes most of (ii)
    floor      zeta 0.02, UWB without noise or bias                         -> what is left: (i) and numerics
tau_c is held at the default value for zeta 0.5 ((N2.8), 0.57 s) in every variant, because (N2.8) would otherwise
give tau_c = 0 without noise and ~2.8 s at zeta 0.02, changing the estimator as well as the error source.

Per run (method 'ours', reference 'always'): velocity error at the start of each gap (max over gaps), largest rise
of the velocity error within a gap above its start value, velocity error max while hidden, position estimation error
max while hidden, extra formation error max.

--method ours_c1 (D63, maths note 4) reruns the same variants with C1 into results/phase3/vel_diag_c1; tau_c is then
held at C1's own default for zeta 0.5 (jerk rule, note 4 §5). Extra metrics: velocity error at tau = tau_c (max over
gaps) and the median time of the velocity peak after the gap starts.

Run (PowerShell):
    .\\.venv\\Scripts\\python.exe scripts\\vel_diagnostic.py --workers 7
    .\\.venv\\Scripts\\python.exe scripts\\vel_diagnostic.py --method ours_c1 --workers 4
    .\\.venv\\Scripts\\python.exe scripts\\vel_diagnostic.py --aggregate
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

OUT = ROOT / "results" / "phase3" / "vel_diag"
OUTS = {"ours": OUT, "ours_c1": ROOT / "results" / "phase3" / "vel_diag_c1"}
ZETA_MAIN = 0.5
VARIANTS = {
    "default": ["--zeta", "0.5"],
    "noisefree": ["--zeta", "0.5", "--range-sigma", "0", "--dir-sigma-deg", "0", "--bias-deg", "0"],
    "lowzeta": ["--zeta", "0.02"],
    "floor": ["--zeta", "0.02", "--range-sigma", "0", "--dir-sigma-deg", "0", "--bias-deg", "0"],
}
COLS = ("vel_start_max", "vel_rise_max", "est_vel_max_hidden", "est_pos_max_hidden", "extra_form_max",
        "vel_at_tauc_max", "vel_peak_tau_median")


def default_tau_c(rp, case, follower: int, method: str = "ours") -> float:
    """tau_c of the method at zeta 0.5 and the default UWB ((N2.8) for ours, as in D60; jerk rule for ours_c1)."""
    args = rp.make_parser().parse_args(["--scenario", "A", "--t-hidden", "5", "--follower", str(follower),
                                        "--zeta", str(ZETA_MAIN)])
    fol, scen, _, _ = rp.setup(args, case)
    return rp.build(args, method, case, fol, scen)[4]


def gap_velocity_metrics(tr, tau_c: float = float("nan")) -> dict:
    """Velocity error at gap starts, its largest rise within a gap (m/s), the error at tau = tau_c and the median
    time of the peak after the gap starts (s)."""
    from vsfc.sim.visibility import hidden_intervals
    ev = tr.est_vel_error
    starts, rises, at_tc, peak_tau = [], [], [], []
    for a, b in hidden_intervals(tr.t, tr.visible):
        idx = np.flatnonzero((tr.t >= a) & (tr.t < b))
        if idx.size == 0:
            continue
        starts.append(ev[idx[0]])
        rises.append(ev[idx].max() - ev[idx[0]])
        peak_tau.append(tr.t[idx[np.argmax(ev[idx])]] - a)
        k = np.searchsorted(tr.t[idx] - a, tau_c) if np.isfinite(tau_c) else idx.size
        if k < idx.size:
            at_tc.append(ev[idx[k]])
    return {"vel_start_max": max(starts, default=0.0), "vel_rise_max": max(rises, default=0.0),
            "vel_at_tauc_max": max(at_tc, default=float("nan")),
            "vel_peak_tau_median": float(np.median(peak_tau)) if peak_tau else float("nan")}


def run_job(job):
    import run_phase2 as rp
    from vsfc.config import load_case_study
    from vsfc.sim.phase2 import simulate_phase2

    method, variant, follower, seed, T = job
    path = OUTS[method] / "jobs" / f"{variant}_f{follower}_s{seed}.csv"
    if path.exists():
        return path
    t0 = time.time()
    case = load_case_study()
    tau_c = default_tau_c(rp, case, follower, method)
    argv = ["--scenario", "A", "--t-hidden", "5", "--follower", str(follower), "--seed", str(seed),
            "--T", str(T), "--tau-c", str(tau_c)] + VARIANTS[variant]
    args = rp.make_parser().parse_args(argv)
    fol, scen, _, system = rp.setup(args, case)
    x0 = system.initial_state(np.zeros(3), np.zeros(3), np.zeros(3))
    ctrl, est, uwb, vis, _ = rp.build(args, "always", case, fol, scen)
    ref = simulate_phase2(system, ctrl, est, vis, uwb, x0, T, args.h)
    ctrl, est, uwb, vis, tau_used = rp.build(args, method, case, fol, scen)
    tr = simulate_phase2(system, ctrl, est, vis, uwb, x0, T, args.h)
    row = {"variant": variant, "follower": follower, "seed": seed, "tau_c": tau_used,
           "method": method, **{k: float(v) for k, v in rp.summarise(tr, ref).items()},
           **gap_velocity_metrics(tr, tau_used)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        w.writeheader()
        w.writerow(row)
    tmp.replace(path)
    print(f"done {path.name} in {time.time() - t0:.0f} s", flush=True)
    return path


def aggregate(out: Path = OUT) -> None:
    rows = []
    for p in sorted((out / "jobs").glob("*.csv")):
        with open(p, encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    if not rows:
        print("no finished jobs")
        return
    groups = {}
    for r in rows:
        groups.setdefault((int(r["follower"]), r["variant"]), []).append(r)
    order = {v: k for k, v in enumerate(VARIANTS)}
    table = []
    for g in sorted(groups, key=lambda g: (g[0], order[g[1]])):
        rs = groups[g]
        e = {"follower": g[0], "variant": g[1], "n_seeds": len(rs), "tau_c": float(rs[0]["tau_c"])}
        for c in COLS:
            v = np.array([float(r.get(c) or "nan") for r in rs])
            e[f"{c}_median"], e[f"{c}_max"] = float(np.median(v)), float(v.max())
        table.append(e)
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()} for e in table)
    lines = [f"velocity-error diagnostic, scenario A5, method {rows[0].get('method', 'ours')}, paper controller, "
             "omega 1.5, tau_c held at the "
             "zeta-0.5 default; median [max] over seeds. v_start = velocity error at gap start (max over gaps), "
             "v_rise = largest rise within a gap, vel = velocity error max while hidden (m/s); est = position "
             "estimation error max while hidden, extra = extra formation error max (m); v_tc = velocity error at "
             "tau_c (m/s), t_peak = median time of the velocity peak after the gap starts (s)", ""]
    for e in table:
        lines.append(f"f{e['follower']} {e['variant']:9s} n={e['n_seeds']} tau_c {e['tau_c']:.2f}: "
                     + "  ".join(f"{lab} {e[c + '_median']:.3f} [{e[c + '_max']:.3f}]" for lab, c in
                                 zip(("v_start", "v_rise", "vel", "est", "extra", "v_tc", "t_peak"), COLS)))
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="ours", choices=tuple(OUTS))
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--followers", default="2,3")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--T", type=float, default=50.0)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args(argv)
    if a.aggregate:
        aggregate(OUTS[a.method])
        return 0
    jobs = [(a.method, v, int(f), int(s), a.T) for v in a.variants.split(",") for f in a.followers.split(",")
            for s in a.seeds.split(",")]
    print(f"{len(jobs)} jobs x 2 runs, {a.workers} workers -> {OUTS[a.method].relative_to(ROOT)}", flush=True)
    with Pool(a.workers) as pool:
        for _ in pool.imap_unordered(run_job, jobs):
            pass
    aggregate(OUTS[a.method])
    return 0


if __name__ == "__main__":
    sys.exit(main())
