"""Phase 3 final statistics: paired significance tests on the 30-seed runs of scripts/final_stats.py (D62, D64).

[Eng] Design (D64):
- Pairs: the reference method ('ours' by default) and each other method on the same (set, scenario, follower,
  controller, seed); runs with the same seed share the leader, world and UWB noise, so the comparison is paired.
- Test: two-sided Wilcoxon signed-rank test on the paired differences d = x_ref - x_other (scipy.stats.wilcoxon,
  zeros dropped, exact distribution when there are no ties and n <= 50, normal approximation otherwise).
- Effect sizes: median paired difference, and the matched-pairs rank-biserial correlation
  r = (W+ - W-) / (W+ + W-) in [-1, 1] (negative = the reference has smaller errors).
- A run that lost formation (diverged, E28) is worse than every finite value: it gets a value larger than any
  finite value in its comparison, so the rank test counts it as the worst outcome without inventing a number.
  Divergence counts are compared separately with an exact McNemar test (binomial on the discordant pairs).
- Multiple comparisons: Holm correction within each family = (set, metric), over all scenarios, followers,
  controllers and compared methods.

Run (PowerShell), after final_stats.py has written results/phase3/final/<set>/all.csv (--aggregate):
    .\\.venv\\Scripts\\python.exe scripts\\stat_tests.py
    .\\.venv\\Scripts\\python.exe scripts\\stat_tests.py --reference predict --others frozen   (check on baselines)
Writes results/phase3/final/<set>/tests_<reference>.csv and tests_<reference>.txt.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results" / "phase3" / "final"
METRICS = ("est_pos_max_hidden", "est_vel_slow_max_hidden", "extra_form_max", "extra_form_rms",
           "mu_rate_rms_hidden")   # command roughness while hidden (N/s), added 2026-12-03 (D75)


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (same order as the input); NaN entries are skipped and stay NaN."""
    p = np.asarray(pvalues, float)
    out = np.full(p.shape, np.nan)
    idx = np.flatnonzero(np.isfinite(p))
    m = idx.size
    if m == 0:
        return out
    order = idx[np.argsort(p[idx], kind="stable")]
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * p[i]))
        out[i] = running
    return out


def rank_biserial(d) -> float:
    """Matched-pairs rank-biserial correlation of paired differences d (zeros dropped): (W+ - W-) / (W+ + W-)."""
    d = np.asarray(d, float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def worst_as_large(x_ref, x_other):
    """Replace +inf (diverged) by a value larger than every finite value of the comparison (rank-preserving)."""
    x_ref, x_other = np.asarray(x_ref, float), np.asarray(x_other, float)
    both = np.concatenate([x_ref, x_other])
    finite = both[np.isfinite(both)]
    big = (np.abs(finite).max() + 1.0) * 10.0 if finite.size else 1.0
    return np.where(np.isinf(x_ref), big, x_ref), np.where(np.isinf(x_other), big, x_other)


def paired_test(x_ref, x_other) -> dict:
    """Wilcoxon signed-rank on d = x_ref - x_other (+inf = diverged = worst). NaN pairs are dropped."""
    x_ref, x_other = np.asarray(x_ref, float), np.asarray(x_other, float)
    keep = ~(np.isnan(x_ref) | np.isnan(x_other))
    a, b = worst_as_large(x_ref[keep], x_other[keep])
    d = a - b
    nz = d[d != 0]
    res = {"n": int(keep.sum()), "n_nonzero": int(nz.size), "median_ref": float(np.median(x_ref[keep])) if keep.any()
           else math.nan, "median_other": float(np.median(x_other[keep])) if keep.any() else math.nan,
           "median_diff": float(np.median(d)) if d.size else math.nan, "rank_biserial": rank_biserial(d),
           "p": math.nan}
    if nz.size >= 1:
        ties = np.unique(np.abs(nz)).size < nz.size
        method = "exact" if (nz.size <= 50 and not ties) else "approx"
        res["p"] = float(stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method=method).pvalue)
    return res


def mcnemar_exact(div_ref, div_other) -> dict:
    """Exact McNemar on paired divergence flags: b = ref only, c = other only; p = two-sided binomial(b, b + c)."""
    div_ref, div_other = np.asarray(div_ref, bool), np.asarray(div_other, bool)
    b, c = int(np.sum(div_ref & ~div_other)), int(np.sum(~div_ref & div_other))
    p = float(stats.binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0
    return {"div_ref": int(div_ref.sum()), "div_other": int(div_other.sum()), "only_ref": b, "only_other": c, "p": p}


def _value(r, metric) -> float:
    if int(float(r.get("diverged", 0) or 0)):
        return math.inf
    v = r.get(metric, "")
    return float(v) if v not in ("", None) else math.nan


def run_tests(rows, reference: str, others, metrics=METRICS):
    """All comparisons for one set; returns (metric rows, divergence rows), Holm-adjusted per metric."""
    by = {}
    for r in rows:
        by[(r["scenario"], int(r["follower"]), r["controller"], r["method"], int(r["seed"]))] = r
    cases = sorted({k[:3] for k in by})
    out, div = [], []
    for sc, fl, ctl in cases:
        for o in others:
            seeds = sorted(s for (a, b_, c, m, s) in by if (a, b_, c, m) == (sc, fl, ctl, reference)
                           and (sc, fl, ctl, o, s) in by)
            if not seeds:
                continue
            ref = [by[(sc, fl, ctl, reference, s)] for s in seeds]
            oth = [by[(sc, fl, ctl, o, s)] for s in seeds]
            dr = [bool(int(float(r.get("diverged", 0) or 0))) for r in ref]
            do = [bool(int(float(r.get("diverged", 0) or 0))) for r in oth]
            div.append({"scenario": sc, "follower": fl, "controller": ctl, "other": o, "n": len(seeds),
                        **mcnemar_exact(dr, do)})
            for m in metrics:
                xr, xo = [_value(r, m) for r in ref], [_value(r, m) for r in oth]
                if all(math.isnan(v) for v in xr + xo):
                    continue
                out.append({"scenario": sc, "follower": fl, "controller": ctl, "metric": m, "other": o,
                            **paired_test(xr, xo)})
    for m in metrics:
        idx = [i for i, e in enumerate(out) if e["metric"] == m]
        adj = holm([out[i]["p"] for i in idx])
        for i, a in zip(idx, adj):
            out[i]["p_holm"] = float(a)
    return out, div


def write(set_dir: Path, reference: str, out, div) -> None:
    with open(set_dir / f"tests_{reference}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows({k: (round(v, 6) if isinstance(v, float) else v) for k, v in e.items()} for e in out)
    lines = [f"paired tests, reference {reference} (d = reference - other; negative median_diff / rank-biserial = "
             "reference better); Wilcoxon signed-rank, two-sided, Holm per metric; diverged = worst", ""]
    for e in out:
        lines.append(f"{e['scenario']:3s} f{e['follower']} {e['controller']:5s} {e['metric']:24s} vs {e['other']:8s} "
                     f"n={e['n']:2d}  median {e['median_ref']:.3f} vs {e['median_other']:.3f}  "
                     f"diff {e['median_diff']:+.3f}  r {e['rank_biserial']:+.2f}  p {e['p']:.2e}  "
                     f"p_holm {e['p_holm']:.2e}")
    lines += ["", "lost formation (exact McNemar on paired seeds):", ""]
    for e in div:
        lines.append(f"{e['scenario']:3s} f{e['follower']} {e['controller']:5s} vs {e['other']:8s} n={e['n']:2d}  "
                     f"{reference} {e['div_ref']}, {e['other']} {e['div_other']}  p {e['p']:.3f}")
    (set_dir / f"tests_{reference}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="main,robust")
    ap.add_argument("--root", default=None, help="results folder (default results/phase3/final; camera-noise runs: results/phase3/camnoise/px0.5)")
    ap.add_argument("--reference", default="ours")
    ap.add_argument("--others", default="kf,kf_cv,predict,frozen,no_calib")
    a = ap.parse_args(argv)
    global FINAL
    if a.root:
        FINAL = ROOT / a.root
    for set_name in a.sets.split(","):
        path = FINAL / set_name / "all.csv"
        if not path.exists():
            print(f"{path} missing: run final_stats.py --aggregate first")
            continue
        with open(path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        out, div = run_tests(rows, a.reference, [o for o in a.others.split(",") if o != a.reference])
        if out:
            write(FINAL / set_name, a.reference, out, div)
        else:
            print(f"{set_name}: no paired runs for reference {a.reference}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
