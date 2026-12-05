"""Camera-noise check (K-c, maths note 7), runs (2) -> (3) unattended (D83).

Waits for the KF q re-check sweeps (sweep.py --param kf_q / kf_q_cv --cam-px 0.5) to finish, chooses each filter's
process noise q by the D73 rule written as a fixed procedure, then starts the 30-seed comparison with the noisy camera:

    rule (D73, [Eng]):  w(q) = worst-seed extra formation error over the 8 scenario/follower rows (max of
                        extra_form_max_max); r(q) = median over the rows of the hidden-step command rate RMS.
                        Candidates: w(q) <= min_q w + TOL (TOL = 0.06 m, the margin accepted for kf_cv in D73);
                        choose the candidate with the smallest r(q).
    check: on the exact-camera sweeps (register 6e, K7) the rule returns D73's choice (kf 0.013, kf_cv 0.13).

Usage (PowerShell):
    .\\.venv\\Scripts\\python.exe scripts\\camnoise_chain.py --check            # rule on the exact-camera sweeps
    .\\.venv\\Scripts\\python.exe scripts\\camnoise_chain.py --wait-pid <pid>   # wait, choose, run final_stats
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "results" / "phase3"
TOL = 0.06
METHODS = "always,ours_c1t,no_calib_c1t,kf,kf_cv"


def table(dirs) -> dict:
    """q -> (w, r) from one or more sweep summary.csv files (merged)."""
    rows = {}
    for d in dirs:
        with open(P3 / d / "summary.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.setdefault(float(r["x"]), []).append(r)
    out = {}
    for q, rs in sorted(rows.items()):
        w = max(float(r["extra_form_max_max"]) for r in rs)
        rr = float(np.median([float(r["mu_rate_rms_hidden_median"]) for r in rs]))
        out[q] = (w, rr, len(rs))
    return out


def choose(tab: dict) -> float:
    best = min(w for w, _, _ in tab.values())
    cand = {q: v for q, v in tab.items() if v[0] <= best + TOL}
    return min(cand, key=lambda q: cand[q][1])


def report(name, tab, q) -> str:
    lines = [f"{name}: q  worst-seed extra formation (m)  median command rate (N/s)  rows"]
    lines += [f"  {k:<8g} {w:7.3f} {r:8.2f} {n:3d}" + ("   <- chosen" if k == q else "") for k, (w, r, n) in tab.items()]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--wait-pid", type=int, default=None)
    ap.add_argument("--cam-px", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args(argv)
    if a.check:
        for name, dirs in (("kf", ("kf_q", "kf_q_low")), ("kf_cv", ("kf_q_cv", "kf_q_cv_low"))):
            tab = table(dirs)
            print(report(name, tab, choose(tab)))
        return 0
    if a.wait_pid is not None:
        import ctypes
        k32 = ctypes.windll.kernel32
        hnd = k32.OpenProcess(0x00100000, False, a.wait_pid)       # SYNCHRONIZE
        if hnd:
            print(f"waiting for PID {a.wait_pid} ...", flush=True)
            k32.WaitForSingleObject(hnd, 0xFFFFFFFF)
            k32.CloseHandle(hnd)
    for d in ("camnoise_kf_q", "camnoise_kf_q_cv"):
        if not (P3 / d / "summary.csv").exists():
            print(f"{d}/summary.csv missing: the q re-check did not finish; run 3 not started", flush=True)
            return 1
    tab_kf, tab_cv = table(["camnoise_kf_q"]), table(["camnoise_kf_q_cv"])
    for name, tab in (("kf", tab_kf), ("kf_cv", tab_cv)):
        if any(n != 8 for _, _, n in tab.values()):
            print(f"{name}: incomplete sweep (rows != 8); run 3 not started", flush=True)
            return 1
    q_kf, q_cv = choose(tab_kf), choose(tab_cv)
    text = (f"KF q at the noisy camera (sigma_px {a.cam_px}), D83 rule, TOL {TOL} m, {time.strftime('%Y-%m-%d %H:%M')}\n"
            + report("kf", tab_kf, q_kf) + "\n" + report("kf_cv", tab_cv, q_cv) + "\n")
    out = P3 / "camnoise"
    out.mkdir(parents=True, exist_ok=True)
    (out / "kf_q_choice.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "final_stats.py"), "--methods", METHODS,
           "--cam-px", str(a.cam_px), "--kf-q", str(q_kf), "--kf-q-cv", str(q_cv), "--workers", str(a.workers)]
    print("starting: " + " ".join(cmd), flush=True)
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
