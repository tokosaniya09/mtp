"""Phase 3 sweep 1: the stage-1 -> stage-2 switch time tau_c of the two-stage hidden estimator (D54).

[Ours] (N2.6) sets tau_c = sqrt(2 B_r / zeta) from the worst-case stage-2 ball B_r (2.82 s for omega = 1,
zeta = 0.2, 5 deg design angle). The proofs hold for any tau_c (the bound changes with it), so tau_c is a design
choice; this sweep measures what each value costs. tau_c = 0: UWB correction from the first instant of a gap;
tau_c = inf: prediction only (the 'predict' baseline).

Per job (scenario, follower, seed): one full-visibility reference run ('always', for the extra formation error,
D50) and one 'ours' run per tau_c, all with the same leader, world and UWB noise. Scenarios:
    A2, A5  scenario A, manoeuvring leader (seeded), 4 gaps of 2 s / 5 s, 3 s visible between
    B1T     pillar field with the zig-zag route, pillar placement seeded by the seed (D53)
    B2T     wall, leader jogs while hidden (D53); the seed changes only the UWB noise
Each job writes results/phase3/tau_c/jobs/<scenario>_f<n>_s<seed>.csv; finished jobs are skipped (resumable).

Run (PowerShell; ~25 min per job, jobs in parallel; the full grid takes about 2-3 h on 8 threads):
    .\\.venv\\Scripts\\python.exe scripts\\sweep_tau_c.py --workers 7
    .\\.venv\\Scripts\\python.exe scripts\\sweep_tau_c.py --aggregate
Smoke test: --scenarios A2 --followers 2 --seeds 0 --taus 0,inf --T 12 --out smoke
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
DEFAULT_TAUS = "0,0.5,typ,1,1.5,2,rule,4,inf"
METRICS = ["est_pos_max_hidden", "est_pos_mean_hidden", "est_vel_max_hidden", "extra_form_max", "extra_form_rms",
           "hidden_total", "n_gaps"]


TAU_RULES = {"rule": "worst", "typ": "typical"}                   # (N2.6) and (N2.8) (D55), via run_phase2.build


def _tau_value(tok: str):
    return None if tok in TAU_RULES else float(tok)


def run_job(job):
    """One (scenario, follower, seed): reference + one 'ours' run per tau_c. Returns the csv path."""
    import run_phase2 as rp
    from vsfc.config import load_case_study
    from vsfc.sim.phase2 import simulate_phase2

    key, follower, seed, taus, T, out_dir = job
    path = out_dir / f"{key}_f{follower}_s{seed}.csv"
    if path.exists():
        return path
    argv = SCENARIO_ARGS[key] + ["--follower", str(follower), "--seed", str(seed), "--world-seed", str(seed),
                                 "--T", str(T)]
    args = rp.make_parser().parse_args(argv)
    case = load_case_study()
    fol, scen, leader, system = rp.setup(args, case)
    x0 = system.initial_state(np.zeros(3), np.zeros(3), np.zeros(3))
    t0 = time.time()
    ctrl, est, uwb, vis, _ = rp.build(args, "always", case, fol, scen)
    ref = simulate_phase2(system, ctrl, est, vis, uwb, x0, T, args.h)
    rows = []
    for tok in taus:
        args.tau_c = _tau_value(tok)
        args.tau_rule = TAU_RULES.get(tok, "typical")
        ctrl, est, uwb, vis, tau_c = rp.build(args, "ours", case, fol, scen)
        tr = simulate_phase2(system, ctrl, est, vis, uwb, x0, T, args.h)
        clr = scen.world.clearance(rp.follower_positions(system, tr)) if scen is not None else None
        row = rp.summarise(tr, ref, clr)
        rows.append({"scenario": key, "follower": follower, "seed": seed, "tau_label": tok, "tau_c": tau_c,
                     **{k: float(v) for k, v in row.items()}})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)                                             # only complete jobs count as done
    print(f"done {path.name} in {time.time() - t0:.0f} s", flush=True)
    return path


def aggregate(out_dir: Path) -> None:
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
    groups = {}
    for r in rows:
        groups.setdefault((r["scenario"], int(r["follower"]), r["tau_label"]), []).append(r)
    order = {t: k for k, t in enumerate(DEFAULT_TAUS.split(","))}
    keys = sorted(groups, key=lambda g: (g[0], g[1], order.get(g[2], 99)))
    table = []
    for g in keys:
        rs = groups[g]
        entry = {"scenario": g[0], "follower": g[1], "tau_label": g[2], "tau_c": float(rs[0]["tau_c"]),
                 "n_seeds": len(rs)}
        for m in ("est_pos_max_hidden", "est_pos_mean_hidden", "extra_form_max", "extra_form_rms"):
            v = np.array([float(r[m]) for r in rs])
            entry[f"{m}_median"], entry[f"{m}_max"] = float(np.median(v)), float(v.max())
        table.append(entry)
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()} for e in table)

    lines = ["tau_c sweep: median [max] over seeds; est = estimation error max while hidden (m), "
             "form = extra formation error max (m)", ""]
    for e in table:
        lines.append(f"{e['scenario']:4s} f{e['follower']} tau {e['tau_label']:>4s} ({e['tau_c']:5.2f} s) "
                     f"n={e['n_seeds']}: est {e['est_pos_max_hidden_median']:.3f} [{e['est_pos_max_hidden_max']:.3f}]"
                     f"  form {e['extra_form_max_median']:.3f} [{e['extra_form_max_max']:.3f}]")
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # figure: per scenario, median (line) and seed max (thin) vs tau_c; inf drawn at the right edge
    INK, MUTED, GRID = "#2b2b2a", "#6b6a64", "#e6e5e0"
    COL = {2: "#2a78d6", 3: "#eb6834"}
    scens = sorted({e["scenario"] for e in table})
    fig, axes = plt.subplots(2, len(scens), figsize=(3.2 * len(scens), 5.4), squeeze=False, sharex=True)
    finite = [e["tau_c"] for e in table if math.isfinite(e["tau_c"])]
    x_inf = max(finite) * 1.35 if finite else 1.0
    for j, s in enumerate(scens):
        for i, (m, lab) in enumerate((("est_pos_max_hidden", "estimation error max (m)"),
                                      ("extra_form_max", "extra formation error max (m)"))):
            ax = axes[i, j]
            for fl in (2, 3):
                es = sorted([e for e in table if e["scenario"] == s and e["follower"] == fl],
                            key=lambda e: e["tau_c"])
                if not es:
                    continue
                x = [e["tau_c"] if math.isfinite(e["tau_c"]) else x_inf for e in es]
                ax.plot(x, [e[f"{m}_median"] for e in es], color=COL[fl], marker="o", ms=3, lw=1.6,
                        label=f"follower {fl} (median)")
                ax.plot(x, [e[f"{m}_max"] for e in es], color=COL[fl], lw=0.8, ls="--", label=f"follower {fl} (max)")
                for lab_, ls_ in (("rule", ":"), ("typ", "-.")):
                    rule = [e for e in es if e["tau_label"] == lab_]
                    if rule:
                        ax.axvline(rule[0]["tau_c"], color=MUTED, lw=0.8, ls=ls_)
            ax.grid(True, color=GRID, lw=0.6)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.tick_params(colors=MUTED, labelsize=8)
            if j == 0:
                ax.set_ylabel(lab, color=INK, fontsize=9)
            if i == 0:
                ax.set_title(s, color=INK, fontsize=10, loc="left")
            if i == 1:
                ax.set_xlabel("tau_c (s); right edge = inf (prediction only)", color=INK, fontsize=8)
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle("tau_c sweep (dotted: worst-case rule (N2.6); dash-dot: typical rule (N2.8))", color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out_dir / "tau_c_sweep.png", dpi=150)
    plt.close(fig)
    print(f"saved {(out_dir / 'tau_c_sweep.png').relative_to(ROOT)}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default="A2,A5,B1T,B2T")
    ap.add_argument("--followers", default="2,3")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--taus", default=DEFAULT_TAUS, help="comma list; 'rule' = (N2.6), 'typ' = (N2.8) (D55), 'inf' = prediction only")
    ap.add_argument("--T", type=float, default=50.0)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--out", default="tau_c")
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args(argv)
    out_dir = ROOT / "results" / "phase3" / a.out
    if a.aggregate:
        aggregate(out_dir)
        return 0
    taus = a.taus.split(",")
    jobs = [(k, int(f), int(s), taus, a.T, out_dir / "jobs") for k in a.scenarios.split(",")
            for f in a.followers.split(",") for s in a.seeds.split(",")]
    print(f"{len(jobs)} jobs x {len(taus) + 1} runs, {a.workers} workers -> {out_dir.relative_to(ROOT)}", flush=True)
    with Pool(a.workers) as pool:
        for p in pool.imap_unordered(run_job, jobs):
            pass
    aggregate(out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
