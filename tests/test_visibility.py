"""Tests for the visibility models (src/vsfc/sim/visibility.py), paper draft eq. (7), scenario A (D51)."""

import numpy as np
import pytest

from vsfc.sim.visibility import AlwaysVisible, GapSchedule, RandomGapSchedule


def test_gap_schedule_intervals():
    s = GapSchedule(t_first=5.0, t_hidden=2.0, t_visible=3.0, n_gaps=3)
    assert s.hidden == [(5.0, 7.0), (10.0, 12.0), (15.0, 17.0)]
    assert s.t_end == 20.0
    np.testing.assert_allclose(s.hidden_lengths(), 2.0)
    np.testing.assert_allclose(s.visible_lengths(), 3.0)


@pytest.mark.parametrize("t, vis", [(0.0, True), (4.999, True), (5.0, False), (6.999, False), (7.0, True),
                                    (10.5, False), (16.0, False), (17.0, True), (100.0, True)])
def test_gap_schedule_visibility(t, vis):
    assert GapSchedule(5.0, 2.0, 3.0, 3).visible(t) is vis


def test_zero_gaps_is_always_visible():
    s = GapSchedule(5.0, 2.0, 3.0, 0)
    assert all(s.visible(t) for t in np.linspace(0, 50, 101))


def test_random_schedule_respects_ranges_and_seed():
    a = RandomGapSchedule(t_first=5.0, t_final=200.0, hidden_range=(1.0, 10.0), visible_range=(0.5, 2.0), seed=3)
    b = RandomGapSchedule(t_first=5.0, t_final=200.0, hidden_range=(1.0, 10.0), visible_range=(0.5, 2.0), seed=3)
    assert a.hidden == b.hidden
    h, v = a.hidden_lengths(), a.visible_lengths()
    assert h[:-1].min() >= 1.0 and h.max() <= 10.0          # last gap may be cut at t_final
    assert v.min() >= 0.5 and v.max() <= 2.0
    assert a.hidden[0][0] == 5.0 and a.hidden[-1][1] <= 200.0
    assert a.hidden != RandomGapSchedule(5.0, 200.0, (1.0, 10.0), (0.5, 2.0), seed=4).hidden


def test_bad_inputs_rejected():
    with pytest.raises(ValueError):
        GapSchedule(-1.0, 2.0, 3.0, 1)
    with pytest.raises(ValueError):
        RandomGapSchedule(0.0, 10.0, (2.0, 1.0), (1.0, 2.0))


def test_always_visible_and_common_interface():
    p, R, q = np.zeros(3), np.eye(3), np.ones(3)
    for model in (AlwaysVisible(), GapSchedule(1.0, 1.0, 1.0, 1), RandomGapSchedule(1.0, 5.0, (1, 2), (1, 2))):
        assert model.visible(0.5, p_j=p, R_j=R, q_i=q) is True


# ---------------- scenario B: GeometricVisibility (D52) ----------------

from vsfc.dynamics import euler_to_rotation  # noqa: E402
from vsfc.sim.visibility import GeometricVisibility, hidden_intervals  # noqa: E402
from vsfc.sim.world import Pillar, World, nominal_paths, scenario_b1, scenario_b2  # noqa: E402


def test_field_of_view_limits():
    vis = GeometricVisibility(World(()))
    p = np.zeros(3)
    assert vis.visible(0.0, p_j=p, R_j=np.eye(3), q_i=np.array([4.0, 1.0, 1.0]))      # formation: ~14 deg
    assert not vis.visible(0.0, p_j=p, R_j=np.eye(3), q_i=np.array([-4.0, 0.0, 0.0]))  # behind
    assert vis.in_view(p, np.eye(3), [1.0, 0.99, 0.0]) and not vis.in_view(p, np.eye(3), [1.0, 1.01, 0.0])
    t35 = np.tan(np.deg2rad(35.0))
    assert vis.in_view(p, np.eye(3), [1.0, 0.0, 0.99 * t35]) and not vis.in_view(p, np.eye(3), [1.0, 0.0, 1.01 * t35])
    R = euler_to_rotation(np.array([0.0, 0.0, np.pi / 2]))                             # yawed 90 deg: looks +y
    assert not vis.in_view(p, R, [4.0, 1.0, 1.0]) and vis.in_view(p, R, [1.0, 4.0, 1.0])


def test_line_of_sight_with_marker_margin():
    w = World((Pillar(np.array([2.0, 0.0]), 0.25, 8.0),))
    vis = GeometricVisibility(w)
    p, R = np.zeros(3), np.eye(3)
    assert not vis.visible(0.0, p_j=p, R_j=R, q_i=np.array([4.0, 0.0, 0.0]))
    q = np.array([4.0, 0.6, 0.0])                     # passes the axis at 0.3 m: clear of 0.25, not of 0.35
    assert not vis.visible(0.0, p_j=p, R_j=R, q_i=q) and not vis.obstructed(p, q)
    assert vis.visible(0.0, p_j=p, R_j=R, q_i=np.array([4.0, 0.8, 0.0]))
    with pytest.raises(ValueError):
        vis.visible(0.0)


def test_hidden_intervals():
    t = np.arange(10) * 0.5
    v = np.array([1, 1, 0, 0, 1, 0, 1, 1, 0, 0], bool)
    assert hidden_intervals(t, v) == [(1.0, 2.0), (2.5, 3.0), (4.0, 4.5)]
    assert hidden_intervals(t, np.ones(10, bool)) == []


def _nominal(sc, follower):
    vis = GeometricVisibility(sc.world)
    t, paths = nominal_paths(sc.leader, T=50.0, dt=0.01)
    q = paths[0] + np.array([0.0, 0.0, 1.0])
    v = [vis.visible(tt, p_j=a, R_j=np.eye(3), q_i=b) for tt, a, b in zip(t, paths[follower], q)]
    return hidden_intervals(t, np.array(v))


@pytest.mark.parametrize("follower", [1, 2])
def test_b1_many_short_gaps(follower):
    """Measured 2026-11-27 (seed 0): f2 7 gaps 0.93-3.23 s, f3 8 gaps 0.94-1.71 s, ~9.1 s hidden each."""
    g = _nominal(scenario_b1(0), follower)
    L = np.array([b - a for a, b in g])
    assert 6 <= len(g) <= 9 and np.median(L) < 1.2 and 8.0 < L.sum() < 10.0
    assert g[0][0] > 10.0                                     # visible at the start (calibration time)


@pytest.mark.parametrize("follower", [1, 2])
def test_b2_one_long_gap(follower):
    """Measured 2026-11-27: one gap of 11.66 s (f2, from 13.5 s) / 11.67 s (f3, from 12.2 s)."""
    g = _nominal(scenario_b2(), follower)
    assert len(g) == 1 and g[0][1] - g[0][0] == pytest.approx(11.66, abs=0.05) and g[0][0] > 12.0


def _turning(sc, t):
    return np.array([np.linalg.norm(sc.leader.state(tt)[2]) > 1e-9 for tt in t])


@pytest.mark.parametrize("follower", [1, 2])
def test_b1t_short_gaps_mostly_during_turns(follower):
    """Measured 2026-11-27 (seed 0): 7 gaps each, ~8.3 / 9.3 s hidden, 92 % / 76 % of it while the leader turns."""
    from vsfc.sim.world import scenario_b1t
    sc = scenario_b1t(0)
    g = _nominal(sc, follower)
    assert 6 <= len(g) <= 9 and 7.5 < sum(b - a for a, b in g) < 10.0
    t = np.arange(0.0, 50.0, 0.01)
    hid = np.zeros(len(t), bool)
    for a, b in g:
        hid |= (t >= a) & (t < b)
    assert (hid & _turning(sc, t)).sum() / hid.sum() > 0.7


@pytest.mark.parametrize("follower", [1, 2])
def test_b2t_whole_jog_hidden(follower):
    """Measured 2026-11-27: one 16.1 s gap (f2 13.5-29.6 s, f3 12.5-28.6 s); the jog's turns run 13.4-27.4 s."""
    from vsfc.sim.world import scenario_b2t
    sc = scenario_b2t()
    g = _nominal(sc, follower)
    assert len(g) == 1 and g[0][1] - g[0][0] == pytest.approx(16.08, abs=0.05)
    t = np.arange(0.0, 50.0, 0.01)
    turn = _turning(sc, t)
    a, b = g[0]
    assert turn[(t < a - 0.2) | (t > b)].sum() == 0          # no turning outside the gap (0.2 s slack at the start)
