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
