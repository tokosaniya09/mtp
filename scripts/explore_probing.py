"""Run the exploratory gap-strategy sweep for D43 and write a summary table.

[Eng] exploratory study (see src/vsfc/sim/probing_explore.py for the model and its simplifications).
Usage (PowerShell, from the repository root):
    .\\.venv\\Scripts\\python.exe scripts\\explore_probing.py --seeds 10
Output: results/explore_probing/summary.csv and a printed table.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import time

import numpy as np

from vsfc.sim.probing_explore import METHODS, simulate

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--a-leader", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--t-hidden", type=float, nargs="+", default=[0.5, 1.0, 2.0, 3.0, 5.0])
    args = ap.parse_args()

    out_dir = ROOT / "results" / "explore_probing"
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = ["max_est_err_hidden", "max_side_err_hidden", "max_form_err", "rms_form_err", "probe_fraction_hidden"]
    rows = []
    t0 = time.time()
    for a_l in args.a_leader:
        for t_h in args.t_hidden:
            for m in METHODS:
                vals = {k: [] for k in keys}
                for s in range(args.seeds):
                    res = simulate(m, a_l, t_h, seed=1000 + s)   # same seeds for every method (paired)
                    for k in keys:
                        vals[k].append(res[k])
                row = {"a_leader": a_l, "t_hidden": t_h, "method": m, "seeds": args.seeds}
                for k in keys:
                    row[k + "_mean"] = float(np.mean(vals[k]))
                    row[k + "_p90"] = float(np.percentile(vals[k], 90))
                rows.append(row)
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"{len(rows)} cells x {args.seeds} seeds in {time.time() - t0:.0f} s -> {out_dir / 'summary.csv'}")
    print("Mean over seeds (m). est = max estimation error in gaps, side = its sideways part, "
          "form = max formation error, probe% = share of gap time spent probing")
    for a_l in args.a_leader:
        print(f"\nleader acceleration bound {a_l} m/s^2")
        print(f"{'T_hidden':>8} | " + " | ".join(f"{m:^27}" for m in METHODS))
        print(f"{'':>8} | " + " | ".join(f"{'est':>6} {'side':>6} {'form':>6} {'pr%':>5}" for _ in METHODS))
        for t_h in args.t_hidden:
            cells = [r for r in rows if r["a_leader"] == a_l and r["t_hidden"] == t_h]
            txt = " | ".join(f"{c['max_est_err_hidden_mean']:6.2f} {c['max_side_err_hidden_mean']:6.2f} "
                             f"{c['max_form_err_mean']:6.2f} {100 * c['probe_fraction_hidden_mean']:5.0f}"
                             for c in cells)
            print(f"{t_h:8.1f} | {txt}")


if __name__ == "__main__":
    main()
