"""Tests for the paired significance tests of the final statistics (scripts/stat_tests.py, D64)."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stat_tests import holm, mcnemar_exact, paired_test, rank_biserial, run_tests  # noqa: E402


def test_holm_known_example():
    # sorted 0.005, 0.01, 0.03, 0.04 -> 4x, 3x, 2x, 1x = 0.02, 0.03, 0.06, 0.04 -> monotone 0.02, 0.03, 0.06, 0.06
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    out = holm([0.2, math.nan, 0.9])
    assert math.isnan(out[1]) and out[0] == pytest.approx(0.4) and out[2] == pytest.approx(0.9)
    np.testing.assert_allclose(holm([0.6, 0.7]), [1.0, 1.0])      # 2 x 0.6 capped at 1; monotone


def test_rank_biserial_known_values():
    assert rank_biserial([-1.0, -2.0, -0.5]) == -1.0
    assert rank_biserial([1.0, -2.0, 3.0]) == pytest.approx((1 + 3 - 2) / 6)
    assert rank_biserial([0.0, 0.0]) == 0.0


def test_paired_test_matches_scipy_and_detects_a_shift():
    rng = np.random.default_rng(0)
    base = rng.uniform(0.5, 1.5, 30)
    ours = base - 0.2 + rng.normal(0, 0.02, 30)
    res = paired_test(ours, base)
    assert res["n"] == 30 and res["rank_biserial"] == -1.0 and res["median_diff"] < 0
    assert res["p"] == pytest.approx(stats.wilcoxon(ours - base, method="exact").pvalue)
    assert res["p"] < 1e-6


def test_no_difference_gives_large_p():
    rng = np.random.default_rng(1)
    a, b = rng.normal(1, 0.1, 30), rng.normal(1, 0.1, 30)
    assert paired_test(a, b)["p"] > 0.05


def test_diverged_counts_as_worst_without_breaking_the_test():
    rng = np.random.default_rng(2)
    ours = rng.uniform(0.2, 0.4, 30)
    other = ours + rng.normal(0.0, 0.05, 30)
    worse = other.copy(); worse[:3] = math.inf                  # three baseline runs lost formation
    r0, r1 = paired_test(ours, other), paired_test(ours, worse)
    assert np.isfinite(r1["median_diff"]) and np.isfinite(r1["p"])
    assert r1["rank_biserial"] < r0["rank_biserial"]            # the diverged runs count against the baseline
    both = paired_test([math.inf, 0.3], [math.inf, 0.5])        # both diverged: a zero difference, dropped
    assert both["n_nonzero"] == 1


def test_mcnemar_exact():
    r = mcnemar_exact([False] * 30, [True] * 5 + [False] * 25)
    assert (r["only_ref"], r["only_other"]) == (0, 5)
    assert r["p"] == pytest.approx(2 * 0.5 ** 5)
    assert mcnemar_exact([False] * 4, [False] * 4)["p"] == 1.0


def test_run_tests_pairs_by_seed_and_adjusts_per_metric():
    rng = np.random.default_rng(3)
    rows = []
    for sc in ("A2", "A5"):
        for s in range(30):
            base = rng.uniform(0.5, 1.0)
            for m, x in (("ours", base * 0.5), ("predict", base), ("frozen", base * 1.1)):
                rows.append({"scenario": sc, "follower": "2", "controller": "paper", "method": m, "seed": str(s),
                             "diverged": "0", "extra_form_max": str(x), "est_pos_max_hidden": str(x)})
    rows.append({"scenario": "A5", "follower": "2", "controller": "paper", "method": "ours", "seed": "99",
                 "diverged": "0", "extra_form_max": "0.1", "est_pos_max_hidden": "0.1"})   # unpaired: ignored
    out, div = run_tests(rows, "ours", ["predict", "frozen"], metrics=("extra_form_max", "est_pos_max_hidden"))
    assert len(out) == 2 * 2 * 2 and len(div) == 4
    assert all(e["n"] == 30 and e["rank_biserial"] == -1.0 for e in out)
    fam = [e for e in out if e["metric"] == "extra_form_max"]
    np.testing.assert_allclose([e["p_holm"] for e in fam], holm([e["p"] for e in fam]))
