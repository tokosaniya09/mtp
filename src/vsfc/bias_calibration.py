"""Camera-based calibration of the UWB direction bias while the leader is visible (D45, D48); note 2 §4.

[Ours] Linear model (N2.7), body frame, small angles: y = b_b - ell_b ~= (phi_b + phi_n) x ell_b = -sk(ell_b) phi,
where ell_b = R_j^T s / ||s|| is the camera's line of sight (s = e + s*, r = x* s) and b_b = R_j^T b the UWB
direction. Least squares over the visible samples, with forgetting factor lam ([Eng], tracks a slowly varying
bias):
    minimise sum_k lam^(K-k) || y_k + sk(ell_k) phi ||^2
    normal equations: A phi = c,  A = sum lam^(K-k) (I - ell_k ell_k^T),  c = sum lam^(K-k) ell_k x y_k
using -sk(ell)^2 = I - ell ell^T (unit ell) and sk(ell) y = ell x y. For a constant ell this is (N2.8):
phi_hat_perp = ell x mean(y). The component of phi along ell is not observable (and does not move the reading
while the line of sight stays at ell).

[Eng] E27: the solve uses only the observable directions: eigen-decompose A = sum w_i v_i v_i^T and keep the
directions with w_i >= rel_tol * max(w) (truncated pseudo-inverse); the others are set to zero. A small ridge
(the first version, eps = 1e-6) is not enough: with a nearly constant line of sight, A is nearly singular and
noise in c along the weak direction was amplified to a 180 deg rotation about ell (scenario B2T, follower 2), which
mirrors the reading as soon as the line of sight moves. With rel_tol = 1e-2, a kept direction has at least about
sqrt(1e-2) rad = 5.7 deg of line-of-sight excitation.

Units: rad (body frame). Plant-agnostic (working rule 10).
"""

from __future__ import annotations

import numpy as np


class DirectionBiasCalibrator:
    """Recursive least squares for phi_b. lam: forgetting factor per sample (0 < lam <= 1); rel_tol: relative
    eigenvalue threshold of the truncated solve (E27)."""

    def __init__(self, lam: float = 0.995, rel_tol: float = 1e-2):
        if not 0.0 < lam <= 1.0:
            raise ValueError("lam must be in (0, 1]")
        if not 0.0 < rel_tol < 1.0:
            raise ValueError("rel_tol must be in (0, 1)")
        self.lam, self.rel_tol = float(lam), float(rel_tol)
        self.A = np.zeros((3, 3))
        self.c = np.zeros(3)
        self.n = 0

    @property
    def estimate(self) -> np.ndarray:
        """phi_hat_b (3,) rad, body frame; zero before the first sample."""
        if self.n == 0:
            return np.zeros(3)
        w, V = np.linalg.eigh(self.A)
        keep = w >= self.rel_tol * w.max()
        Vk = V[:, keep]
        return Vk @ ((Vk.T @ self.c) / w[keep])

    def update(self, b: np.ndarray, s: np.ndarray, R_j: np.ndarray) -> np.ndarray:
        """Add one sample taken while the leader is visible.

        b: UWB direction (9), virtual frame, unit (3,); s: camera feature s = e + s* (3,) (direction of r);
        R_j: follower attitude (3, 3). Returns the new estimate."""
        ell_b = R_j.T @ (np.asarray(s, float) / np.linalg.norm(s))
        b_b = R_j.T @ (np.asarray(b, float) / np.linalg.norm(b))
        y = b_b - ell_b
        self.A = self.lam * self.A + (np.eye(3) - np.outer(ell_b, ell_b))
        self.c = self.lam * self.c + np.cross(ell_b, y)
        self.n += 1
        return self.estimate
