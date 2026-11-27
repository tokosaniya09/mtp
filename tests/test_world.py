"""Tests for the scenario B geometry (src/vsfc/sim/world.py, D52): segment tests, clearance, worlds B1 and B2."""

import numpy as np
import pytest

from vsfc.config import load_case_study
from vsfc.sim.world import PAPER_OFFSETS, Box, Pillar, World, nominal_paths, scenario_b1, scenario_b2

PIL = Pillar(np.array([0.0, 0.0]), radius=0.5, height=4.0)
BOX = Box(np.array([-1.0, -1.0, 0.0]), np.array([1.0, 1.0, 3.0]))


@pytest.mark.parametrize("a, b, hit", [
    ([-2, 0, 1], [2, 0, 1], True),          # straight through
    ([-2, 0.49, 1], [2, 0.49, 1], True),    # grazes inside the radius
    ([-2, 0.51, 1], [2, 0.51, 1], False),   # just outside
    ([-2, 0, 4.5], [2, 0, 4.5], False),     # above the top
    ([-2, 0, 5.0], [2, 0, 3.0], True),      # comes down through the top cap region at the axis (z = 4 at x = 0)
    ([-3, 0, 1], [-1, 0, 1], False),        # ends before the pillar
    ([0.1, 0.1, 1], [0.2, 0.1, 1], True),   # entirely inside
    ([0.0, 0.0, 6], [0.0, 0.0, 5], False),  # vertical, above
    ([0.0, 0.0, 6], [0.0, 0.0, 2], True),   # vertical, into the pillar
])
def test_pillar_segment(a, b, hit):
    assert PIL.segment_hits(np.array(a, float), np.array(b, float)) is hit


def test_pillar_margin_grows_radius_and_height():
    a, b = np.array([-2, 0.55, 1.0]), np.array([2, 0.55, 1.0])
    assert not PIL.segment_hits(a, b, 0.0)
    assert PIL.segment_hits(a, b, 0.1)
    a, b = np.array([-2, 0.0, 4.05]), np.array([2, 0.0, 4.05])
    assert not PIL.segment_hits(a, b, 0.0) and PIL.segment_hits(a, b, 0.1)


def test_pillar_segment_matches_dense_sampling():
    rng = np.random.default_rng(0)
    for _ in range(300):
        a, b = rng.uniform([-3, -3, -1], [3, 3, 6]), rng.uniform([-3, -3, -1], [3, 3, 6])
        s = np.linspace(0, 1, 4001)[:, None]
        pts = a + s * (b - a)
        sampled = bool(np.any(PIL.clearance(pts) < 0))
        exact = PIL.segment_hits(a, b)
        if sampled != exact:                                   # only allowed for tangential (measure-zero) cases
            assert abs(PIL.clearance(pts).min()) < 2e-3


@pytest.mark.parametrize("a, b, hit", [
    ([-2, 0, 1], [2, 0, 1], True),
    ([-2, 1.01, 1], [2, 1.01, 1], False),
    ([-2, -2, 1], [2, 2, 1], True),          # diagonal through
    ([-2, 0, 3.2], [2, 0, 3.2], False),      # above the roof
    ([-3, 0, 1], [-1.5, 0, 1], False),       # stops short
    ([2, 0.0, 1], [0.0, 1.5, 1], True),      # clips the corner: inside for s in [0.5, 0.67]
    ([2, 0.0, 1], [0.5, 2.0, 1], False),     # passes the corner outside (x <= 1 needs s >= 2/3, y <= 1 s <= 1/2)
])
def test_box_segment(a, b, hit):
    assert BOX.segment_hits(np.array(a, float), np.array(b, float)) is hit


def test_box_segment_matches_dense_sampling():
    rng = np.random.default_rng(1)
    for _ in range(300):
        a, b = rng.uniform([-3, -3, -1], [3, 3, 5]), rng.uniform([-3, -3, -1], [3, 3, 5])
        pts = a + np.linspace(0, 1, 4001)[:, None] * (b - a)
        sampled = bool(np.any(BOX.clearance(pts) < 0))
        if sampled != BOX.segment_hits(a, b):
            assert abs(BOX.clearance(pts).min()) < 2e-3


def test_clearance_values():
    np.testing.assert_allclose(PIL.clearance(np.array([[2.0, 0, 1], [0, 0, 6.0], [0.3, 0, 1], [3.5, 0, 8.0]])),
                               [1.5, 2.0, -0.2, 5.0])
    np.testing.assert_allclose(BOX.clearance(np.array([[3.0, 0, 1], [0, 0, 1.0], [2.0, 2.0, 1.0]])),
                               [2.0, -1.0, np.sqrt(2)])
    w = World((PIL, Box(np.array([5.0, -1, 0]), np.array([6.0, 1, 3]))))
    np.testing.assert_allclose(w.clearance(np.array([[4.0, 0, 1]])), [1.0])
    assert World(()).clearance(np.zeros((2, 3)))[0] == np.inf
    assert not World(()).segment_obstructed(np.zeros(3), np.ones(3))


def test_paper_offsets_match_config():
    case = load_case_study()
    h = np.asarray(case.leader.sphere_offset, float)
    for f, off in zip(case.followers, PAPER_OFFSETS):
        np.testing.assert_allclose(h - np.asarray(f.delta, float), off)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_b1_pillars_keep_clear_of_nominal_paths(seed):
    sc = scenario_b1(seed)
    assert len(sc.world.obstacles) == 10
    _, paths = nominal_paths(sc.leader, T=50.0, dt=0.01)
    for p in paths:
        assert sc.world.clearance(p).min() >= 0.6 - 0.02     # 0.6 m by construction (sampled at 0.05 s)
    again = scenario_b1(seed).world.obstacles                 # seeded
    np.testing.assert_array_equal([q.centre for q in again], [q.centre for q in sc.world.obstacles])


def test_b2_building_clearance_and_leader_bound():
    sc = scenario_b2()
    _, paths = nominal_paths(sc.leader, T=50.0, dt=0.01)
    assert min(sc.world.clearance(p).min() for p in paths) == pytest.approx(1.0, abs=1e-6)
    for s in (sc, scenario_b1(0)):
        assert s.leader.accel_bound == pytest.approx(0.75 ** 2 / 4.0)
        assert s.leader.accel_bound <= 0.2                    # within the D50 bound zeta


def test_turning_worlds_clearance_and_bounds():
    """D53: B1T pillars keep 0.6 m from the zig-zag paths; B2T wall 0.57 m from the follower paths (measured)."""
    from vsfc.sim.world import scenario_b1t, scenario_b2t
    for seed in (0, 1, 2):
        sc = scenario_b1t(seed)
        _, paths = nominal_paths(sc.leader, T=50.0, dt=0.01)
        assert min(sc.world.clearance(p).min() for p in paths) >= 0.6 - 0.02
        assert sc.leader.accel_bound == pytest.approx(0.75 ** 2 / 3.0) and sc.leader.accel_bound <= 0.2
    sc = scenario_b2t()
    _, paths = nominal_paths(sc.leader, T=50.0, dt=0.01)
    assert min(sc.world.clearance(p).min() for p in paths) == pytest.approx(0.572, abs=0.005)
    assert sc.leader.accel_bound <= 0.2
