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


# ---------------- WaypointLeader (D52) ----------------

from vsfc.sim.leaders import WaypointLeader  # noqa: E402

WP = np.array([[0.0, -2.0], [0.0, 6.0], [3.0, 14.0], [3.0, 22.0], [0.0, 30.0], [0.0, 40.0]])


@pytest.fixture
def route():
    return WaypointLeader(WP, altitude=2.0, speed=0.75, turn_radius=4.0)


def test_route_starts_at_first_waypoint_with_constant_speed(route):
    p, v, a = route.state(0.0)
    np.testing.assert_allclose(p, [0.0, -2.0, 2.0])
    for t in np.linspace(0, 60, 601):
        p, v, a = route.state(t)
        assert np.linalg.norm(v) == pytest.approx(0.75)
        assert np.linalg.norm(a) <= route.accel_bound + 1e-12
        assert p[2] == 2.0 and v[2] == 0.0 and a[2] == 0.0


def test_route_derivatives_consistent_and_continuous(route):
    eps = 1e-5
    for t in np.linspace(0.1, 59.9, 400):
        p0, v0, a0 = route.state(t)
        pp, vp, _ = route.state(t + eps)
        pm, vm, _ = route.state(t - eps)
        np.testing.assert_allclose((pp - pm) / (2 * eps), v0, atol=1e-6)            # p is C^1
        assert np.linalg.norm(pp - p0) < 0.75 * eps * 1.0001
        if np.allclose(vp - v0, v0 - vm, atol=1e-9):                                 # away from a jumps
            np.testing.assert_allclose((vp - vm) / (2 * eps), a0, atol=1e-5)


def test_route_corner_geometry(route):
    """The arc passes the corner at distance rho (1 / cos(theta / 2) - 1) and ends on the next line."""
    s = np.linspace(0, 60 * 0.75, 20001)
    pts = np.array([route.at_arc_length(x)[0][:2] for x in s])
    theta = np.arctan2(3.0, 8.0)                                                     # turn at (0, 6)
    gap = np.min(np.linalg.norm(pts - WP[1], axis=1))
    assert gap == pytest.approx(4.0 * (1 / np.cos(theta / 2) - 1), abs=1e-3)
    on_last = pts[s > 40.0]                                                          # last line x = 0
    np.testing.assert_allclose(on_last[:, 0], 0.0, atol=1e-9)


def test_straight_route_has_zero_bound_and_bad_inputs_rejected():
    assert WaypointLeader(np.array([[0, 0], [0, 10.0]]), 1.0, 1.0, 2.0).accel_bound == 0.0
    with pytest.raises(ValueError):
        WaypointLeader(np.array([[0, 0], [0, 1.0], [5, 1.0]]), 1.0, 1.0, 4.0)        # fillets do not fit
    with pytest.raises(ValueError):
        WaypointLeader(np.array([[0, 0.0]]), 1.0, 1.0, 1.0)
