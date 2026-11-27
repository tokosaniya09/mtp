"""Tests for the UWB range + direction model (src/vsfc/uwb.py): paper draft eqs. (8)-(9), (N2.1), Lemma 1."""

import numpy as np
import pytest

from vsfc.dynamics import euler_to_rotation
from vsfc.uwb import UWBSensor, corrected_position, direction, lemma1_bound, rotation_exp

R_PAPER = np.array([4.0, 1.0, 1.0])     # [Paper] desired relative position of follower 2's leader marker


def _angle(a, b):
    return float(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)))


def test_rotation_exp_is_a_rotation_by_the_right_angle():
    rng = np.random.default_rng(0)
    for _ in range(20):
        phi = rng.normal(0, 0.5, 3)
        R = rotation_exp(phi)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(R) == pytest.approx(1.0)
        np.testing.assert_allclose(R @ phi, phi, atol=1e-12)               # axis unchanged
        u = np.cross(phi, [1.0, 0.3, -0.2]); u /= np.linalg.norm(u)         # vector perpendicular to the axis
        assert _angle(R @ u, u) == pytest.approx(np.linalg.norm(phi))


def test_noise_free_sensor_is_exact():
    s = UWBSensor(range_sigma=0.0, dir_sigma=0.0)
    R_j = euler_to_rotation(np.array([0.1, -0.05, 0.7]))
    d, b = s.measure(R_PAPER, R_j)
    assert d == pytest.approx(np.linalg.norm(R_PAPER))
    np.testing.assert_allclose(b, R_PAPER / np.linalg.norm(R_PAPER), atol=1e-12)


def test_bias_is_in_the_body_frame():
    # 10 deg about the body z axis; with the follower yawed by 90 deg the reading must rotate about the inertial
    # direction R_j e3 (= inertial z here, since yaw keeps z) by the same 10 deg
    phi_b = np.deg2rad([0.0, 0.0, 10.0])
    r = np.array([4.0, 0.0, 0.0])
    for yaw in (0.0, np.pi / 2):
        R_j = euler_to_rotation(np.array([0.0, 0.0, yaw]))
        b = direction(r, R_j, phi_b)
        np.testing.assert_allclose(b, rotation_exp(R_j @ phi_b) @ (r / 4.0), atol=1e-12)
        assert _angle(b, r) == pytest.approx(np.deg2rad(10.0))


def test_corrected_position_recovers_r_with_exact_bias():
    R_j = euler_to_rotation(np.array([0.05, 0.1, 0.3]))
    phi_b = np.deg2rad([2.0, -3.0, 8.0])
    b = direction(R_PAPER, R_j, phi_b)
    z = corrected_position(np.linalg.norm(R_PAPER), b, R_j, phi_b)
    np.testing.assert_allclose(z, R_PAPER, atol=1e-12)


def test_worked_example_1_of_note_2():
    # note 2 §2 worked example: 10 deg bias about body z, 3 deg noise about body y, range +5 cm, R_j = I
    phi = np.deg2rad([0.0, 3.0, 10.0])
    d = np.linalg.norm(R_PAPER) + 0.05
    z = corrected_position(d, direction(R_PAPER, np.eye(3), phi), np.eye(3), np.zeros(3))
    assert np.linalg.norm(z - R_PAPER) == pytest.approx(0.744, abs=1e-3)


def test_lemma1_bound_holds_on_random_cases():
    rng = np.random.default_rng(1)
    for _ in range(2000):
        r = rng.normal(0, 3, 3) + np.array([4.0, 0, 0])
        R_j = euler_to_rotation(rng.normal(0, 0.3, 3))
        phi, phi_hat = rng.normal(0, 0.2, 3), rng.normal(0, 0.2, 3)
        nu = rng.normal(0, 0.1)
        b = direction(r, R_j, phi)
        z = corrected_position(np.linalg.norm(r) + nu, b, R_j, phi_hat)
        b_c = z / (np.linalg.norm(r) + nu)
        assert np.linalg.norm(z - r) <= lemma1_bound(r, b_c, nu) + 1e-12


def test_direction_noise_rms_and_perpendicular():
    s = UWBSensor(range_sigma=0.0, dir_sigma=np.deg2rad(10.0), seed=4)
    R_j = euler_to_rotation(np.array([0.0, 0.1, 0.4]))
    ell_b = R_j.T @ (R_PAPER / np.linalg.norm(R_PAPER))
    phis = np.array([s.direction_noise(R_PAPER, R_j) for _ in range(20000)])
    np.testing.assert_allclose(phis @ ell_b, 0.0, atol=1e-12)
    assert np.sqrt(np.mean(np.sum(phis ** 2, axis=1))) == pytest.approx(np.deg2rad(10.0), rel=0.02)


def test_nlos_option_off_by_default_and_same_random_stream():
    a, b = UWBSensor(seed=7), UWBSensor(seed=7, nlos_range_bias=0.0, nlos_dir_sigma=0.0)
    R_j = np.eye(3)
    for k in range(20):
        da, ba = a.measure(R_PAPER, R_j)
        db, bb = b.measure(R_PAPER, R_j, nlos=(k % 2 == 0))
        assert da == db
        np.testing.assert_array_equal(ba, bb)


def test_nlos_adds_range_bias_and_direction_noise():
    R_j = np.eye(3)
    s = UWBSensor(range_sigma=0.0, dir_sigma=0.0, nlos_range_bias=0.5, nlos_dir_sigma=np.deg2rad(10.0), seed=1)
    d, b = s.measure(R_PAPER, R_j, nlos=False)
    assert d == pytest.approx(np.linalg.norm(R_PAPER))
    np.testing.assert_allclose(b, R_PAPER / np.linalg.norm(R_PAPER), atol=1e-12)
    ang = []
    for _ in range(5000):
        d, b = s.measure(R_PAPER, R_j, nlos=True)
        assert d == pytest.approx(np.linalg.norm(R_PAPER) + 0.5)
        ang.append(_angle(b, R_PAPER))
    assert np.sqrt(np.mean(np.square(ang))) == pytest.approx(np.deg2rad(10.0), rel=0.05)
