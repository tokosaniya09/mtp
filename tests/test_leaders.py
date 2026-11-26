"""Tests for the kinematic leaders (src/vsfc/sim/leaders.py), mainly the Phase 2 ManoeuvringLeader (D50)."""

import numpy as np
import pytest

from vsfc.sim.leaders import ManoeuvringLeader

P0, V0 = np.array([2.5, -1.0, 0.0]), np.array([0.4, 0.5, 0.4])     # [Paper] Sec. VI leader start and velocity


@pytest.fixture
def leader():
    return ManoeuvringLeader.random(P0, V0, zeta=0.2, seed=3)


def test_starts_at_p0_and_bound_equals_zeta(leader):
    np.testing.assert_allclose(leader.state(0.0)[0], P0, atol=1e-12)
    assert leader.accel_bound == pytest.approx(0.2)


def test_acceleration_never_exceeds_bound(leader):
    a = np.array([leader.state(t)[2] for t in np.linspace(0, 300, 30001)])
    assert np.linalg.norm(a, axis=1).max() <= leader.accel_bound + 1e-12


def test_position_velocity_acceleration_consistent(leader):
    h = 1e-4
    for t in (0.0, 3.7, 41.2):
        p_m, v_m, _ = leader.state(t - h)
        p_p, v_p, _ = leader.state(t + h)
        _, v, a = leader.state(t)
        np.testing.assert_allclose((p_p - p_m) / (2 * h), v, atol=1e-7)
        np.testing.assert_allclose((v_p - v_m) / (2 * h), a, atol=1e-7)


def test_mean_velocity_is_v0(leader):
    T = 2000.0
    drift = (leader.state(T)[0] - P0) / T
    # the oscillating part of p is bounded by 2 sum |c| / w^2 per axis
    bound = 2 * (np.abs(leader.c) / leader.w ** 2).sum(axis=1) / T
    assert np.all(np.abs(drift - V0) <= bound + 1e-9)
