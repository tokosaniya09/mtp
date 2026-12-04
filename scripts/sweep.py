"""Phase 3 parameter sweeps of the switched estimator (D54 tau_c, D56 omega; C1 sweeps D64).

[Eng] One sweep varies one parameter of one method; everything else stays at its run_phase2 default:
  method 'ours' (note 2 estimator):
    tau_c     stage-1 -> stage-2 switch time (s); tokens: numbers, 'rule' = (N2.6), 'typ' = (N2.8) (D55),
              'inf' = prediction only
    omega     stage-2 gain (1/s); tau_c follows the default rule (N2.8), so it changes with omega
  methods 'kf' / 'kf_cv' (Kalman filter baseline, maths note 6, D72):
    kf_q      jerk PSD of the constant-acceleration KF (m^2/s^5)
    kf_q_cv   acceleration PSD of the constant-velocity KF (m^2/s^3)
  method 'ours_c1' (C1, maths note 4, D63):
    omega_a   stage-2 acceleration pole (1/s), note 4 K-a; tau_c follows the jerk rule
    fade      stage-1 fade rate of a_hat (1/s), note 4 K-b
    tau_c1    switch time (s); tokens: numbers, 'jrk' = jerk rule (note 4 §5, K-f), 'inf' = prediction only
    omega_c1  stage-2 double pole omega (1/s); tau_c follows the jerk rule
  camera-noise check (K-c, maths note 7; needs --cam-px > 0):
    cam_tau   e_dot differentiator time constant of the noisy camera (s), method 'ours_c1t'; the reference run
              uses the same value (the camera feeds the reference too)
--cam-px (pixels, default 0 = exact camera) gives every run of the sweep the noisy camera (note 7).
Metrics include the slow velocity error (1 s low-pass, run_phase2.slow_velocity_error, D64).
Per job (scenario, follower, seed): one full-visibility reference run ('always', for the extra formation error,
D50) and one 'ours' run per value, all with the same leader, world and UWB noise. Scenarios:
    A2, A5  scenario A, manoeuvring leader (seeded), 4 gaps of 2 s / 5 s, 3 s visible between
    B1T     pillar field with the zig-zag route, pillar placement seeded by the seed (D53)
    B2T     wall, leader jogs while hidden (D53); the seed changes only the UWB noise
Each job writes results/phase3/<out>/jobs/<scenario>_f<n>_s<seed>.csv; finished jobs are skipped (resumable).

Run (PowerShell; jobs in parallel; keep the laptop plugged in and awake):
    .\\.venv\\Scripts\\python.exe scripts\\sweep.py --param omega --workers 7
    .\\.venv\\Scripts\\python.exe scripts\\sweep.py --param omega --aggregate
Smoke test: --param omega --scenarios A2 --followers 2 --seeds 0 --values 1,2 --T 12 --out smoke
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

SCENARIO_ARGS = {"A2": ["--scenario", "A", "--t-hidden", "2"], "A5": ["--scenario", "A", "--t-hidden", "5"],
                 "B1T": ["--scenario", "B1T"], "B2T": ["--scenario", "B2T"]}
TAU_RULES = {"rule": "worst", "typ": "typical"}                   # (N2.6) and (N2.8) (D55), via run_phase2.build
PARAMS = {
    "tau_c": {"values": "0,0.5,typ,1,1.5,2,rule,4,inf", "unit": "s", "x_label": "tau_c (s); right edge = inf",
              "method": "ours"},
    "omega": {"values": "0.5,0.75,1,1.5,2,3", "unit": "1/s", "x_label": "omega (1/s)", "method": "ours"},
    "omega_a": {"values": "0.5,0.75,1,1.5", "unit": "1/s", "x_label": "omega_a (1/s)", "method": "ours_c1"},
    "fade": {"values": "0,0.2,0.5", "unit": "1/s", "x_label": "fade rate lam (1/s)", "method": "ours_c1"},
    "tau_c1": {"values": "0,0.5,1,jrk,2,3,inf", "unit": "s", "x_label": "tau_c (s); right edge = inf",
               "method": "ours_c1"},
    "omega_c1": {"values": "1,1.5,2", "unit": "1/s", "x_label": "omega (1/s)", "method": "ours_c1"},
    "cam_tau": {"values": "0.1,0.2,0.5", "unit": "s", "x_label": "camera e_dot filter tau_d (s)",
                "method": "ours_c1t"},
    "kf_q": {"values": "0.004,0.013,0.04,0.13,0.4", "unit": "m^2/s^5", "x_label": "kf jerk PSD q (m^2/s^5)",
             "method": "kf", "log": True},
    "kf_q_cv": {"values": "0.004,0.013,0.04,0.13,0.4", "unit": "m^2/s^3", "x_label": "kf_cv acceleration PSD q (m^2/s^3)",
                "method": "kf_cv", "log": True},
}
SMOOTH_METRICS = tuple((f"{m}{s}", "") for m in ("mu_rate_rms_hidden", "body_rate_rms_hidden", "torque_rms_hidden")
                       for s in ("", "_ref"))                     # D57, present only in runs after D57
AGG_METRICS = (("est_pos_max_hidden", "estimation error max (m)"),
               ("est_vel_max_hidden", "velocity est. error max (m/s)"),
               ("est_vel_slow_max_hidden", "slow velocity error max (m/s)"),     # D64; absent before
               ("extra_form_max", "extra formation error max (m)"))


def apply_value(args, param: str, tok: str) -> None:
    """Set one sweep value on the run_phase2 arguments."""
    if param == "tau_c":
        args.tau_c = None if tok in TAU_RULES else float(tok)
        args.tau_rule = TAU_RULES.get(tok, "typical")
    elif param == "omega":
        args.omega = float(tok)
        args.tau_c, args.tau_rule = None, "typical"
    elif param == "omega_a":
        args.omega_a, args.tau_c = float(tok), None
    elif param == "fade":
        args.fade, args.tau_c = float(tok), None
    elif param == "tau_c1":
        args.tau_c = None if tok == "jrk" else float(tok)
    elif param == "omega_c1":
        args.omega, args.tau_c = float(tok), None
    elif param == "cam_tau":
        args.cam_tau = float(tok)
    elif param == "kf_q":
        args.kf_q = float(tok)
    elif param == "kf_q_cv":
        args.kf_q_cv = float(tok)
    else:
        raise ValueError(f"unknown parameter {param!r}")


def run_job(job):
    """One (scenario, follower, seed): reference + one 'ours' run per value. Returns the csv path."""
    import run_phase2 as rp
    from vsfc.config import load_case_study
    from vsfc.sim.phase2 import simulate_phase2

    param, key, follower, seed, values, T, out_dir, cam_px = job
    path = out_dir / f"{key}_f{follower}_s{seed}.csv"
    if path.exists():
        return path
    argv = SCENARIO_ARGS[key] + ["--follower", str(follower), "--seed", str(seed), "--world-seed", str(seed),
                                 "--T", str(T), "--cam-px", str(cam_px)]
    args = rp.make_parser().parse_args(argv)
    case = load_case_study()
    fol, scen, leader, system = rp.setup(args, case)
    x0 = system.initial_state(np.zeros(3), np.zeros(3), np.zeros(3))
    t0 = time.time()
    if param != "cam_tau":                                        # cam_tau: one reference per value (below)
        ctrl, est, uwb, vis, _ = rp.build(args, "always", case, fol, scen)
        ref = simulate_phase2(system, ctrl, est, vis, uwb, x0, T, args.h, camera=rp.make_camera(args, case, fol))
    rows = []
    for tok in values:
        apply_value(args, param, tok)
        if param == "cam_tau":                                    # the camera also feeds the reference run
            ctrl, est, uwb, vis, _ = rp.build(args, "always", case, fol, scen)
            ref = simulate_phase2(system, ctrl, est, vis, uwb, x0, T, args.h, camera=rp.make_camera(args, case, fol))
        ctrl, est, uwb, vis, tau_c = rp.build(args, PARAMS[param]["method"], case, fol, scen)
        tr = simulate_phase2(system, ctrl, est, vis, uwb, x0, T, args.h, camera=rp.make_camera(args, case, fol))
        clr = scen.world.clearance(rp.follower_positions(system, tr)) if scen is not None else None
        row = rp.summarise(tr, ref, clr)
        rows.append({"scenario": key, "follower": follower, "seed": seed, "param": param, "label": tok,
                     "method": PARAMS[param]["method"], "omega": args.omega, "omega_a": args.omega_a,
                     "fade": args.fade, "tau_c": tau_c, "kf_q": args.kf_q, "kf_q_cv": args.kf_q_cv,
                     "cam_px": args.cam_px, "cam_tau": args.cam_tau, **{k: float(v) for k, v in row.items()}})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)                                             # only complete jobs count as done
    print(f"done {path.name} in {time.time() - t0:.0f} s", flush=True)
    return path


def _x_value(param: str, r: dict) -> float:
    col = {"tau_c": "tau_c", "tau_c1": "tau_c", "omega": "omega", "omega_c1": "omega", "omega_a": "omega_a",
           "fade": "fade", "kf_q": "kf_q", "kf_q_cv": "kf_q_cv", "cam_tau": "cam_tau"}[param]
    return float(r[col])


def aggregate(out_dir: Path, param: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for p in sorted((out_dir / "jobs").glob("*.csv")):
        with open(p, encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    if not rows:
        print("no finished jobs")
        return
    for r in rows:                                                # files from sweep_tau_c.py before D56
        r.setdefault("label", r.get("tau_label"))
    groups = {}
    for r in rows:
        groups.setdefault((r["scenario"], int(r["follower"]), r["label"]), []).append(r)
    keys = sorted(groups, key=lambda g: (g[0], g[1], _x_value(param, groups[g][0])))
    table = []
    for g in keys:
        rs = groups[g]
        entry = {"scenario": g[0], "follower": g[1], "label": g[2], "x": _x_value(param, rs[0]),
                 "tau_c": float(rs[0]["tau_c"]), "n_seeds": len(rs)}
        for m, _ in AGG_METRICS + (("est_pos_mean_hidden", ""), ("extra_form_rms", "")) + SMOOTH_METRICS:
            if m not in rs[0]:
                continue
            v = np.array([float(r[m]) for r in rs])
            entry[f"{m}_median"], entry[f"{m}_max"] = float(np.median(v)), float(v.max())
        table.append(entry)
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()} for e in table)

    unit = PARAMS[param]["unit"]
    lines = [f"{param} sweep: median [max] over seeds; est = estimation error max while hidden (m), "
             "vel = velocity estimation error max while hidden (m/s), slow = the same after a 1 s low-pass (D64), "
             "form = extra formation error max (m)", ""]
    for e in table:
        lines.append(f"{e['scenario']:4s} f{e['follower']} {param} {e['label']:>4s} ({e['x']:5.2f} {unit}, "
                     f"tau_c {e['tau_c']:5.2f} s) n={e['n_seeds']}: "
                     f"est {e['est_pos_max_hidden_median']:.3f} [{e['est_pos_max_hidden_max']:.3f}]  "
                     f"vel {e['est_vel_max_hidden_median']:.3f} [{e['est_vel_max_hidden_max']:.3f}]  "
                     + (f"slow {e['est_vel_slow_max_hidden_median']:.3f} [{e['est_vel_slow_max_hidden_max']:.3f}]  "
                        if "est_vel_slow_max_hidden_median" in e else "")
                     + f"form {e['extra_form_max_median']:.3f} [{e['extra_form_max_max']:.3f}]")
    if "mu_rate_rms_hidden_median" in table[0]:
        lines += ["", "smoothness over the hidden steps (median; ref = always-visible run, same window): "
                  "mu rate RMS (N/s), body rate RMS (rad/s), torque RMS (N m)", ""]
        for e in table:
            lines.append(f"{e['scenario']:4s} f{e['follower']} {param} {e['label']:>4s}: "
                         f"mu_rate {e['mu_rate_rms_hidden_median']:.3f} (ref {e['mu_rate_rms_hidden_ref_median']:.3f})  "
                         f"body_rate {e['body_rate_rms_hidden_median']:.4f} "
                         f"(ref {e['body_rate_rms_hidden_ref_median']:.4f})  "
                         f"torque {e['torque_rms_hidden_median']:.5f} (ref {e['torque_rms_hidden_ref_median']:.5f})")
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # figure: per scenario (columns) and metric (rows), median (line) and seed max (dashed) vs the parameter
    INK, MUTED, GRID = "#2b2b2a", "#6b6a64", "#e6e5e0"
    COL = {2: "#2a78d6", 3: "#eb6834"}
    scens = sorted({e["scenario"] for e in table})
    metrics = [(m, lab) for m, lab in AGG_METRICS if f"{m}_median" in table[0]]     # older sweeps lack 'slow'
    fig, axes = plt.subplots(len(metrics), len(scens), figsize=(3.2 * len(scens), 2.7 * len(metrics)),
                             squeeze=False, sharex=True)
    finite = [e["x"] for e in table if math.isfinite(e["x"])]
    x_inf = max(finite) * 1.35 if finite else 1.0
    for j, s in enumerate(scens):
        for i, (m, lab) in enumerate(metrics):
            ax = axes[i, j]
            for fl in (2, 3):
                es = sorted([e for e in table if e["scenario"] == s and e["follower"] == fl], key=lambda e: e["x"])
                if not es:
                    continue
                x = [e["x"] if math.isfinite(e["x"]) else x_inf for e in es]
                ax.plot(x, [e[f"{m}_median"] for e in es], color=COL[fl], marker="o", ms=3, lw=1.6,
                        label=f"follower {fl} (median)")
                ax.plot(x, [e[f"{m}_max"] for e in es], color=COL[fl], lw=0.8, ls="--", label=f"follower {fl} (max)")
                if param in ("tau_c", "tau_c1"):
                    for lab_, ls_ in (("rule", ":"), ("typ", "-."), ("jrk", "-.")):
                        mark = [e for e in es if e["label"] == lab_]
                        if mark:
                            ax.axvline(mark[0]["x"], color=MUTED, lw=0.8, ls=ls_)
            ax.grid(True, color=GRID, lw=0.6)
            if PARAMS[param].get("log"):
                ax.set_xscale("log")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.tick_params(colors=MUTED, labelsize=8)
            if j == 0:
                ax.set_ylabel(lab, color=INK, fontsize=9)
            if i == 0:
                ax.set_title(s, color=INK, fontsize=10, loc="left")
            if i == len(metrics) - 1:
                ax.set_xlabel(PARAMS[param]["x_label"], color=INK, fontsize=8)
    axes[0, 0].legend(fontsize=7, frameon=False)
    title = f"{param} sweep"
    if param == "tau_c":
        title += " (dotted: worst-case rule (N2.6); dash-dot: typical rule (N2.8))"
    elif param == "omega":
        title += " (tau_c from the typical rule (N2.8) at each omega)"
    elif param == "tau_c1":
        title += " (C1; dash-dot: jerk rule, note 4 §5)"
    elif param in ("omega_a", "fade", "omega_c1"):
        title += " (C1, maths note 4; tau_c from the jerk rule)"
    fig.suptitle(title, color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    name = f"{param}_sweep.png"
    fig.savefig(out_dir / name, dpi=150)
    plt.close(fig)
    print(f"saved {(out_dir / name).relative_to(ROOT)}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--param", choices=sorted(PARAMS), required=True)
    ap.add_argument("--values", default=None, help="comma list; default per parameter (see module docstring)")
    ap.add_argument("--scenarios", default="A2,A5,B1T,B2T")
    ap.add_argument("--followers", default="2,3")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--T", type=float, default=50.0)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--out", default=None, help="folder under results/phase3 (default: the parameter name)")
    ap.add_argument("--cam-px", type=float, default=0.0, help="noisy camera, pixels (K-c, maths note 7); 0 = exact")
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args(argv)
    if a.param == "cam_tau" and not a.cam_px > 0.0:
        raise SystemExit("--param cam_tau needs --cam-px > 0")
    out_dir = ROOT / "results" / "phase3" / (a.out or a.param)
    if a.aggregate:
        aggregate(out_dir, a.param)
        return 0
    values = (a.values or PARAMS[a.param]["values"]).split(",")
    jobs = [(a.param, k, int(f), int(s), values, a.T, out_dir / "jobs", a.cam_px) for k in a.scenarios.split(",")
            for f in a.followers.split(",") for s in a.seeds.split(",")]
    n_runs = 2 * len(values) if a.param == "cam_tau" else len(values) + 1
    print(f"{a.param}: {len(jobs)} jobs x {n_runs} runs, {a.workers} workers -> "
          f"{out_dir.relative_to(ROOT)}", flush=True)
    with Pool(a.workers) as pool:
        for _ in pool.imap_unordered(run_job, jobs):
            pass
    aggregate(out_dir, a.param)
    return 0


if __name__ == "__main__":
    sys.exit(main())
