"""Proposition 4 (maths note 5 §2.1, D70): what the direction-bias calibration (src/vsfc/bias_calibration.py)
achieves. Checked on the real DirectionBiasCalibrator.

Model (body frame, R_j = I): b_k = exp(sk(phi_b + phi_n,k)) ell_k. Then exactly
    phi_hat - P phi_b = A_P^+ sum_k lam^(K-k) [ (I - ell_k ell_k^T) phi_n,k + ell_k x eps_k ],
    |eps_k| <= e^th - 1 - th, th = |phi_b + phi_n,k|   (remainder of exp(sk x) ell - ell - x x ell)
so  (worst case)  ||phi_hat - P phi_b|| <= kappa (theta_n + e2),  kappa = sum lam^(K-k) / w_min(kept);
    (typical)     RMS ||phi_hat - P phi_b|| ~= sigma sqrt(sum lam^(2j)) / sum lam^j   (constant ell, iid noise
                  perpendicular to ell with total RMS sigma)."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

from vsfc.bias_calibration import DirectionBiasCalibrator


def _perp_noise(rng, ell, size):
    """Noise rotation vector perpendicular to ell (as uwb.direction_noise), given total angle 'size' (rad)."""
    u = np.cross(ell, rng.normal(size=3)); u /= np.linalg.norm(u)
    return size * u


def _kept_projector(A, rel_tol):
    w, V = np.linalg.eigh(A)
    keep = w >= rel_tol * w.max()
    return V[:, keep] @ V[:, keep].T, w[keep].min()


@pytest.mark.parametrize("los_spread", [0.0, 0.15])
def test_worst_case_residual_bound(los_spread):
    rng = np.random.default_rng(21)
    phi_b = np.deg2rad(5.0) * np.array([0.6, -0.8, 0.0])
    theta_n = np.deg2rad(10.0)                            # bounded noise (2 sigma of 5 deg)
    lam = 0.995
    for trial in range(5):
        cal = DirectionBiasCalibrator(lam=lam)
        base = np.array([4.0, 1.0, 1.0]); base /= np.linalg.norm(base)
        weights = 0.0
        for k in range(120):
            ell = Rot.from_rotvec(los_spread * rng.uniform(-1, 1, 3)).apply(base)
            # adversarial-ish: noise on the boundary, a fixed direction (looks like extra bias) or random
            n = _perp_noise(rng, ell, theta_n) if trial % 2 else theta_n * np.cross(ell, np.cross([0, 0, 1.0], ell))
            if np.linalg.norm(n) > theta_n:
                n *= theta_n / np.linalg.norm(n)
            b = Rot.from_rotvec(phi_b + n).apply(ell)
            cal.update(b, ell, np.eye(3))
            weights = lam * weights + 1.0
        P, w_min = _kept_projector(cal.A, cal.rel_tol)
        kappa = weights / w_min
        th = np.linalg.norm(phi_b) + theta_n
        e2 = np.exp(th) - 1 - th
        err = np.linalg.norm(cal.estimate - P @ phi_b)
        assert err <= kappa * (theta_n + e2) + 1e-12


def test_typical_residual_rms():
    rng = np.random.default_rng(22)
    sigma, lam, K = np.deg2rad(5.0), 0.995, 60             # one 3 s visible interval at 20 Hz
    phi_b = np.deg2rad(5.0) * np.array([0.0, 0.6, -0.8])
    ell = np.array([1.0, 0.0, 0.0])
    errs = []
    for _ in range(400):
        cal = DirectionBiasCalibrator(lam=lam)
        for k in range(K):
            g = rng.normal(0.0, sigma / np.sqrt(2.0), 2)
            n = g[0] * np.array([0, 1.0, 0]) + g[1] * np.array([0, 0, 1.0])
            cal.update(Rot.from_rotvec(phi_b + n).apply(ell), ell, np.eye(3))
        P, _ = _kept_projector(cal.A, cal.rel_tol)
        errs.append(np.linalg.norm(cal.estimate - P @ phi_b))
    rms = np.sqrt(np.mean(np.square(errs)))
    j = np.arange(K)
    pred = sigma * np.sqrt(np.sum(lam ** (2 * j))) / np.sum(lam ** j)
    # linearisation bias adds ~|phi|^2/2 ~ 0.2 deg at most; allow it plus sampling error
    assert rms == pytest.approx(pred, abs=np.deg2rad(0.25))
    print(f"typical residual: RMS {np.rad2deg(rms):.2f} deg, predicted {np.rad2deg(pred):.2f} deg")
