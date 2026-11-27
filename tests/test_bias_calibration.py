"""Tests for the UWB direction-bias calibrator (src/vsfc/bias_calibration.py), note 2 §4 (N2.7)-(N2.8)."""

import numpy as np
import pytest

from vsfc.bias_calibration import DirectionBiasCalibrator
from vsfc.dynamics import euler_to_rotation
from vsfc.uwb import direction, rotation_exp

S = np.array([1.0, 0.25, 0.25])          # feature direction of the paper's desired offset [4, 1, 1] / 4


def _perp(phi, ell):
    return phi - ell * (ell @ phi)


def test_constant_line_of_sight_recovers_perpendicular_bias():
    R_j = euler_to_rotation(np.array([0.05, -0.02, 0.3]))
    phi_b = np.deg2rad([0.5, -1.0, 2.0])
    cal = DirectionBiasCalibrator(lam=1.0)
    for _ in range(20):
        est = cal.update(direction(S, R_j, phi_b), S, R_j)
    ell_b = R_j.T @ (S / np.linalg.norm(S))
    np.testing.assert_allclose(est, _perp(phi_b, ell_b), rtol=0.03, atol=1e-5)   # small-angle model error only
    assert abs(est @ ell_b) < 1e-6                                               # unobservable part kept at 0


def test_changing_line_of_sight_recovers_full_bias():
    phi_b = np.deg2rad([0.6, -0.4, 1.0])
    cal = DirectionBiasCalibrator(lam=1.0)
    rng = np.random.default_rng(2)
    for _ in range(200):
        R_j = euler_to_rotation(rng.normal(0, 0.4, 3))
        s = S + rng.normal(0, 0.3, 3)
        est = cal.update(direction(s, R_j, phi_b), s, R_j)
    np.testing.assert_allclose(est, phi_b, rtol=0.02, atol=1e-5)


def test_noise_averages_out():
    # worked example 3 of note 2 in spirit: 5 deg random noise, here 600 samples (30 s at 20 Hz), no forgetting
    rng = np.random.default_rng(0)
    R_j = np.eye(3)
    ell = S / np.linalg.norm(S)
    phi_b = np.deg2rad([0.0, 0.0, 10.0])
    cal = DirectionBiasCalibrator(lam=1.0)
    for _ in range(600):
        phi_n = _perp(rng.normal(0, np.deg2rad(5.0) / np.sqrt(2), 3), ell)
        est = cal.update(rotation_exp(phi_b + phi_n) @ ell, S, R_j)
    left = np.rad2deg(np.linalg.norm(_perp(phi_b, ell) - est))
    assert left < 0.6                     # sigma/sqrt(600) = 0.2 deg, plus the small-angle model error at 10 deg


def test_forgetting_tracks_a_changed_bias():
    cal = DirectionBiasCalibrator(lam=0.98)
    rng = np.random.default_rng(5)
    def feed(phi_b, n):
        for _ in range(n):
            R_j = euler_to_rotation(rng.normal(0, 0.3, 3))
            s = S + rng.normal(0, 0.3, 3)
            cal.update(direction(s, R_j, phi_b), s, R_j)
    feed(np.deg2rad([0.0, 0.0, 1.0]), 300)
    new = np.deg2rad([0.0, 0.5, -1.0])
    feed(new, 600)
    np.testing.assert_allclose(cal.estimate, new, atol=np.deg2rad(0.03))


def test_starts_at_zero_and_rejects_bad_lambda():
    assert np.all(DirectionBiasCalibrator().estimate == 0.0)
    with pytest.raises(ValueError):
        DirectionBiasCalibrator(lam=0.0)


def test_nearly_constant_line_of_sight_does_not_blow_up():
    """E27 regression: formation hold gives a line of sight that varies by ~1e-4 rad; with 5 deg direction noise
    the old ridge solve (eps = 1e-6) could return a ~180 deg rotation about ell. The truncated solve keeps the
    unobservable component at zero and recovers the observable part."""
    rng = np.random.default_rng(11)
    R_j = np.eye(3)
    phi_b = np.deg2rad([0.0, 0.0, 5.0])
    cal = DirectionBiasCalibrator()
    for _ in range(300):
        s = S + rng.normal(0, 1e-4, 3)
        ell = s / np.linalg.norm(s)
        phi_n = _perp(rng.normal(0, np.deg2rad(5.0) / np.sqrt(2), 3), ell)
        cal.update(rotation_exp(phi_b + phi_n) @ ell, s, R_j)
    est = cal.estimate
    ell = S / np.linalg.norm(S)
    assert abs(np.rad2deg(est @ ell)) < 0.5
    assert np.rad2deg(np.linalg.norm(est - _perp(phi_b, ell))) < 1.0
    old = np.linalg.solve(cal.A + 1e-6 * np.eye(3), cal.c)                 # the first version, for the record
    assert np.rad2deg(np.linalg.norm(old)) > 30.0                          # measured: 573 deg (new: 4.9 deg)


def test_rejects_bad_rel_tol():
    with pytest.raises(ValueError):
        DirectionBiasCalibrator(rel_tol=0.0)
