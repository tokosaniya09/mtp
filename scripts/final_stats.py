"""Phase 3 final statistics (D62): 30 held-out seeds per case, one run per job file, so methods can be added later.

[Eng] The baselines ('always', 'predict', 'frozen') do not depend on our estimator, so they run now, while the
velocity improvement (C1) is decided and built; 'ours' and 'no_calib' (an ablation of ours) are added afterwards
into the same folders with --methods ours,no_calib. Everything else is fixed here and must not change between the
two runs:

    seeds   100-129, held out: the tuning sweeps (D54-D61) used seeds 0-4
    set 'main'    paper controller (D50 (a)), zeta 0.2 m/s^2 (run_phase2 default), scenarios A2, A5 (4 gaps of
                  2 s / 5 s), B1, B2 (straight routes, D52), B1T, B2T (turning routes, D53); B1/B1T pillar placement
                  seeded by the seed, B2/B2T: the seed changes only the UWB noise
    set 'robust'  stiffer-controller experiment (D60): zeta 0.5, scenarios A2, A5, controllers 'paper' and 'stiff'
                  (q = 160, results/phase3/q_trial; run scripts/q_trial.py first)
    followers 2 and 3; T = 50 s; h = 1 ms; UWB and estimator at the run_phase2 defaults (omega 1.5, tau_c (N2.8))

A run that leaves the camera model's domain (formation lost, E28) is recorded as diverged with NaN metrics.
'extra' formation errors are formed at aggregation time against the 'always' run of the same case and seed.
Each job writes results/phase3/final/<set>/jobs/<scenario>_f<n>_<controller>_s<seed>_<method>.csv (resumable).

Run (PowerShell; keep the laptop plugged in):
    .\\.venv\\Scripts\\python.exe scripts\\final_stats.py --methods always,predict,frozen --workers 7
    .\\.venv\\Scripts\\python.exe scripts\\final_stats.py --aggregate
Later: --methods ours,no_calib (same command otherwise). Paper's final C1 runs (D80): --methods ours_c1t,no_calib_c1t.
Camera-noise check (K-c, maths note 7): --cam-px 0.5 [--cam-tau <s>] runs the same set-up with a noisy camera into
results/phase3/camnoise/px0.5/ (the exact-camera results in final/ stay untouched). --kf-q / --kf-q-cv override
the Kalman process noise (re-checked at the noisy camera, D83; chosen by scripts/camnoise_chain.py).
Kalman filter baseline (D72, maths note 6): --methods kf,kf_cv, process noise from run_phase2 --kf-q / --kf-q-cv
defaults, which are set to the tuned values (sweep.py --param kf_q / kf_q_cv) before this runs.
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

OUT = ROOT / "results" / "phase3" / "final"                    # exact camera (D15)
CAM_OUT = ROOT / "results" / "phase3" / "camnoise"            # camera-noise check (K-c, note 7): camnoise/px<cam_px>
SEEDS = tuple(range(100, 130))
SCENARIO_ARGS = {"A2": ["--scenario", "A", "--t-hidden", "2"], "A5": ["--scenario", "A", "--t-hidden", "5"],
                 "B1": ["--scenario", "B1"], "B2": ["--scenario", "B2"],
                 "B1T": ["--scenario", "B1T"], "B2T": ["--scenario", "B2T"]}
SETS = {
    "main": {"zeta": 0.2, "scenarios": ("A2", "A5", "B1", "B2", "B1T", "B2T"), "controllers": ("paper",)},
    "robust": {"zeta": 0.5, "scenarios": ("A2", "A5"), "controllers": ("paper", "stiff")},
}
FOLLOWERS = (2, 3)
METHOD_ORDER = ("always", "ours_c1t", "no_calib_c1t", "ours_c1", "no_calib_c1", "ours", "no_calib", "kf", "kf_cv",
                "predict", "frozen")
# 'ours_c1' (C1, D63) at its D63 starting values (omega_a 0.75) ran before the C1 tuning (D74, presentation
# 2026-12-07). After tuning (D76-D79: omega_a 1.0) C1 is rerun as 'ours_c1t' / 'no_calib_c1t' (D80), the paper's
# final runs: --methods ours_c1t,no_calib_c1t. C1 rows record omega_a and fade.
TAU_C_METHODS = ("ours", "no_calib", "ours_c1", "no_calib_c1", "ours_c1t", "no_calib_c1t")   # tau_c recorded
STIFF_Q = 160


def weights_path(controller: str, follower: int) -> Path:
    if controller == "paper":
        return ROOT / "results" / "phase1_5" / f"weights_f{follower}.npz"
    return ROOT / "results" / "phase3" / "q_trial" / f"weights_f{follower}_q{STIFF_Q}.npz"


def out_root(cam_px: float, cam_vel: str = "diff", tag: str = "") -> Path:
    """Results folder: final/ for the exact camera, camnoise/px<cam_px>[_kf][_<tag>]/ for a noisy camera (note 7;
    '_kf' = note 8 camera velocity filter, D86)."""
    if cam_px <= 0.0:
        return OUT
    name = f"px{cam_px:g}" + ("_kf" if cam_vel == "kf" else "") + (f"_{tag}" if tag else "")
    return CAM_OUT / name


def job_path(out, set_name, scenario, follower, controller, seed, method) -> Path:
    return out / set_name / "jobs" / f"{scenario}_f{follower}_{controller}_s{seed}_{method}.csv"


def run_job(job):
    import run_phase2 as rp
    from vsfc.config import load_case_study
    from vsfc.sim.phase2 import simulate_phase2

    set_name, scenario, follower, controller, seed, method, T, cam = job
    out = out_root(cam["px"], cam.get("vel", "diff"), cam.get("tag", ""))
    path = job_path(out, *job[:6])
    if path.exists():
        return path
    t0 = time.time()
    argv = SCENARIO_ARGS[scenario] + ["--follower", str(follower), "--seed", str(seed), "--world-seed", str(seed),
                                      "--zeta", str(SETS[set_name]["zeta"]), "--T", str(T),
                                      "--outer-weights", str(weights_path(controller, follower)),
                                      "--cam-px", str(cam["px"]), "--cam-tau", str(cam["tau"]),
                                      "--cam-vel", cam.get("vel", "diff")]
    for opt, key in (("--kf-q", "kf_q"), ("--kf-q-cv", "kf_q_cv")):  # KF q override (camera-noise check, D83)
        if cam.get(key) is not None:
            argv += [opt, str(cam[key])]
    args = rp.make_parser().parse_args(argv)
    case = load_case_study()
    fol, scen, _, system = rp.setup(args, case)
    x0 = system.initial_state(np.zeros(3), np.zeros(3), np.zeros(3))
    ctrl, est, uwb, vis, tau_c = rp.build(args, method, case, fol, scen)
    row = {"set": set_name, "scenario": scenario, "follower": follower, "controller": controller, "seed": seed,
           "method": method, "zeta": SETS[set_name]["zeta"], "omega": args.omega,
           "tau_c": tau_c if method in TAU_C_METHODS else float("nan"), "diverged": 0, "failure": ""}
    if method in rp.C1_METHODS:
        row.update(omega_a=args.omega_a, fade=args.fade)
    if method in ("kf", "kf_cv"):
        row.update(kf_q=args.kf_q if method == "kf" else args.kf_q_cv)
    if cam["px"] > 0.0:
        row.update(cam_px=cam["px"], cam_hz=args.cam_hz, cam_tau=args.cam_tau)
        if args.cam_vel == "kf":
            row.update(cam_vel="kf", cam_q=args.cam_q)
    try:
        tr = simulate_phase2(system, ctrl, est, vis, uwb, x0, T, args.h, camera=rp.make_camera(args, case, fol))
    except ValueError as exc:                                     # formation lost (E28)
        row.update(diverged=1, failure=str(exc))
        print(f"DIVERGED {path.name}: {exc}", flush=True)
    else:
        clr = scen.world.clearance(rp.follower_positions(system, tr)) if scen is not None else None
        row.update({k: float(v) for k, v in rp.summarise(tr, None, clr).items()})
        row["mu_max"] = float(np.abs(tr.mu).max())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        w.writeheader()
        w.writerow(row)
    tmp.replace(path)
    print(f"done {path.name} in {time.time() - t0:.0f} s", flush=True)
    return path


def aggregate(OUT: Path = OUT) -> None:
    """Per-run table (all.csv, with extra formation errors vs 'always') and a median [max] summary per case."""
    lines = []
    for set_name in SETS:
        rows = []
        for p in sorted((OUT / set_name / "jobs").glob("*.csv")):
            with open(p, encoding="utf-8") as f:
                rows += list(csv.DictReader(f))
        if not rows:
            continue
        ref = {(r["scenario"], r["follower"], r["controller"], r["seed"]): r for r in rows if r["method"] == "always"}
        for r in rows:
            a = ref.get((r["scenario"], r["follower"], r["controller"], r["seed"]))
            ok = a is not None and int(r["diverged"]) == 0 and int(a["diverged"]) == 0
            for m in ("max", "rms"):
                r[f"extra_form_{m}"] = float(r[f"form_{m}"]) - float(a[f"form_{m}"]) if ok else float("nan")
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(OUT / set_name / "all.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="nan")
            w.writeheader()
            w.writerows(rows)
        groups = {}
        for r in rows:
            groups.setdefault((r["scenario"], int(r["follower"]), r["controller"], r["method"]), []).append(r)
        lines += [f"set {set_name} (zeta {SETS[set_name]['zeta']}): median [max] over the seeds that did not "
                  "diverge; est / vel = estimation error max while hidden (m, m/s); form = formation error max (m); "
                  "extra = form - form(always, same seed) (m)", ""]
        for g in sorted(groups, key=lambda g: (g[0], g[1], g[2], METHOD_ORDER.index(g[3]))):
            rs = groups[g]
            ok = [r for r in rs if int(r["diverged"]) == 0]
            s = f"{g[0]:3s} f{g[1]} {g[2]:5s} {g[3]:8s} n={len(rs):2d} diverged={len(rs) - len(ok)}"
            for lab, c in (("est", "est_pos_max_hidden"), ("vel", "est_vel_max_hidden"), ("form", "form_max"),
                           ("extra", "extra_form_max")):
                v = np.array([float(r.get(c, "nan")) for r in ok])
                v = v[np.isfinite(v)]
                if v.size and not (g[3] == "always" and c != "form_max"):
                    s += f"  {lab} {np.median(v):.3f} [{v.max():.3f}]"
            lines.append(s)
        lines.append("")
    if not lines:
        print("no finished jobs")
        return
    (OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--methods", default="always,predict,frozen")
    ap.add_argument("--seeds", default=None, help="comma list; default 100-129 (do not change for the paper)")
    ap.add_argument("--T", type=float, default=50.0)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--cam-px", type=float, default=0.0,
                    help="camera-noise check (K-c, maths note 7): pixels; 0 = exact camera, results in final/")
    ap.add_argument("--cam-tau", type=float, default=0.2, help="noisy camera e_dot filter tau_d, s (note 7 K7-b)")
    ap.add_argument("--kf-q", type=float, default=None,
                    help="kf process noise override (default: run_phase2's, D73); camera-noise check: D83 rule")
    ap.add_argument("--kf-q-cv", type=float, default=None, help="kf_cv process noise override, as --kf-q")
    ap.add_argument("--cam-vel", choices=("diff", "kf"), default="diff",
                    help="noisy camera e_dot: 'diff' (N7.2, run 3) or 'kf' (maths note 8, D86) -> camnoise/px<..>_kf")
    ap.add_argument("--tag", default="", help="suffix of the camnoise folder (e.g. 'dev' for a 5-seed check)")
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args(argv)
    cam = {"px": a.cam_px, "tau": a.cam_tau, "kf_q": a.kf_q, "kf_q_cv": a.kf_q_cv,     # per-run settings (workers)
           "vel": a.cam_vel, "tag": a.tag}
    if a.aggregate:
        aggregate(out_root(a.cam_px, a.cam_vel, a.tag))
        return 0
    seeds = SEEDS if a.seeds is None else tuple(int(s) for s in a.seeds.split(","))
    jobs = []
    for set_name in a.sets.split(","):
        cfg = SETS[set_name]
        for controller in cfg["controllers"]:
            for f in FOLLOWERS:
                if not weights_path(controller, f).exists():
                    raise SystemExit(f"missing {weights_path(controller, f)}")
        jobs += [(set_name, sc, f, c, s, m, a.T, cam) for sc in cfg["scenarios"] for f in FOLLOWERS
                 for c in cfg["controllers"] for s in seeds for m in a.methods.split(",")]
    out = out_root(a.cam_px, a.cam_vel, a.tag)
    todo =[j for j in jobs if not job_path(out, *j[:6]).exists()]
    print(f"{len(jobs)} runs ({len(todo)} to do), {a.workers} workers -> {out.relative_to(ROOT)}", flush=True)
    with Pool(a.workers) as pool:
        for _ in pool.imap_unordered(run_job, todo, chunksize=1):
            pass
    aggregate(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
