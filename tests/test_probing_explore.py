"""Sanity tests for the exploratory probing study (src/vsfc/sim/probing_explore.py, D43)."""

import numpy as np
import pytest

from vsfc.sim.probing_explore import ExploreParams, RelativeKF, leader_acceleration, simulate, visible


def test_leader_acceleration_bound():
    a = leader_acceleration(np.random.default_rng(0), 1.0, 5000, 0.01)
    assert np.max(np.linalg.norm(a, axis=1)) == pytest.approx(1.0)
    assert np.all(leader_acceleration(np.random.default_rng(0), 0.0, 10, 0.01) == 0.0)


def test_visibility_schedule():
    p = ExploreParams()
    assert visible(0.0, p, 2.0)
    assert not visible(p.t_first_visible + 0.5, p, 2.0)
    assert visible(p.t_first_visible + 2.5, p, 2.0)


def test_prediction_exact_without_noise_and_leader_acceleration():
    # Constant-velocity leader, no noise, no bias: the predictor is exact, so errors stay at round-off level.
    out = simulate("predict", a_leader=0.0, t_hidden=3.0, seed=1, noise=False)
    assert out["max_est_err_hidden"] < 1e-9
    assert out["max_form_err"] < 1e-9


def test_range_update_corrects_only_along_line_of_sight():
    kf = RelativeKF(dt=0.01, q=0.0)
    kf.x = np.array([4.0, 0.0, 0.0, 0, 0, 0])
    kf.P = np.diag([1.0, 1.0, 1.0, 1e-6, 1e-6, 1e-6])
    true_r = np.array([4.5, 0.7, 0.0])       # 0.5 m along the LOS, 0.7 m sideways
    kf.update_range(np.linalg.norm(true_r), sigma=1e-3)
    assert kf.x[1] == pytest.approx(0.0, abs=1e-12)   # sideways untouched
    assert kf.x[0] > 4.5                               # along-LOS moved to explain the full range (incl. 2nd order)


def test_frozen_worse_than_prediction_with_turning_leader():
    f = simulate("frozen", a_leader=1.0, t_hidden=2.0, seed=3)
    pr = simulate("predict", a_leader=1.0, t_hidden=2.0, seed=3)
    assert f["max_est_err_hidden"] > pr["max_est_err_hidden"]
