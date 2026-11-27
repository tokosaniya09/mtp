"""UWB range and direction to the leader (D40, D44), paper draft Sec. III-G eqs. (8)-(9); maths note 2 §2.

[Ours] measurement models (paper draft, not the base paper):
    (8)  d = ||r|| + nu                                        range, nu: range noise
    (9)  b = R_j exp(sk(phi_b + phi_n)) R_j^T ell              direction, ell = r / ||r||
         phi_b: bias in the follower's body frame (unknown, constant or slowly varying)
         phi_n: noise in the body frame
    (N2.1) b_c = R_j exp(-sk(phi_hat_b)) R_j^T b,  z = d b_c   bias-corrected position measurement
    Lemma 1: ||z - r|| <= ||r|| theta + |nu|, theta = angle between b_c and ell.

Variables: r = {}^v q_ij (3,) m, leader marker centre relative to the follower in the virtual frame (axes of the
inertial frame); R_j (3, 3) body -> inertial; phi_* (3,) rad, body frame.
[Eng] the UWB antenna is placed at the marker centre (paper draft Sec. III-G placeholder); noise is Gaussian in
simulation (the analysis uses bounds); direction noise is drawn perpendicular to the line of sight with per-axis
standard deviation sigma / sqrt(2), so its total angle has RMS sigma (same convention as the quick study).

Plant-agnostic (working rule 10): functions take vectors and return measurements.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from vsfc.dynamics import skew


def rotation_exp(phi: np.ndarray) -> np.ndarray:
    """exp(sk(phi)) by Rodrigues' formula, (3, 3)."""
    phi = np.asarray(phi, float)
    th = float(np.linalg.norm(phi))
    if th < 1e-12:
        return np.eye(3) + skew(phi)
    K = skew(phi / th)
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def direction(r: np.ndarray, R_j: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Eq. (9): measured unit direction b = R_j exp(sk(phi)) R_j^T ell, phi = phi_b + phi_n (body frame)."""
    ell = np.asarray(r, float) / np.linalg.norm(r)
    return R_j @ rotation_exp(phi) @ (R_j.T @ ell)


def corrected_position(d: float, b: np.ndarray, R_j: np.ndarray, phi_hat_b: np.ndarray) -> np.ndarray:
    """(N2.1): z = d R_j exp(-sk(phi_hat_b)) R_j^T b, (3,) m, virtual frame."""
    return float(d) * (R_j @ rotation_exp(-np.asarray(phi_hat_b, float)) @ (R_j.T @ np.asarray(b, float)))


def lemma1_bound(r: np.ndarray, b_c: np.ndarray, nu_abs: float) -> float:
    """Lemma 1 right-hand side ||r|| theta + |nu| for a corrected direction b_c."""
    ell = np.asarray(r, float) / np.linalg.norm(r)
    theta = float(np.arccos(np.clip(np.dot(ell, b_c) / np.linalg.norm(b_c), -1.0, 1.0)))
    return float(np.linalg.norm(r)) * theta + abs(nu_abs)


@dataclass
class UWBSensor:
    """Sampled UWB range + direction sensor (simulation side, [Eng]).

    range_sigma: m; dir_sigma: rad (RMS total angle); bias: (3,) rad body frame; rate_hz: sample rate.

    [Eng] D52 (4), non-line-of-sight option (off by default): when the direct path is blocked (`nlos=True` in
    `measure`), the range gets an extra positive bias nlos_range_bias (m, longer indirect path) and the direction
    an extra noise of RMS nlos_dir_sigma (rad), drawn like phi_n. No sourced values exist (F15, C12): Phase 3 sweep.
    """

    range_sigma: float = 0.10
    dir_sigma: float = np.deg2rad(5.0)
    bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rate_hz: float = 20.0
    seed: int = 0
    nlos_range_bias: float = 0.0
    nlos_dir_sigma: float = 0.0

    def __post_init__(self):
        self.bias = np.asarray(self.bias, float)
        self._rng = np.random.default_rng(self.seed)

    def direction_noise(self, r: np.ndarray, R_j: np.ndarray, sigma: float | None = None) -> np.ndarray:
        """phi_n (3,) body frame, perpendicular to the line of sight, per-axis std sigma / sqrt(2)
        (sigma = dir_sigma by default)."""
        sigma = self.dir_sigma if sigma is None else sigma
        ell_b = R_j.T @ (np.asarray(r, float) / np.linalg.norm(r))
        m1 = np.cross(ell_b, [1.0, 0.0, 0.0] if abs(ell_b[0]) < 0.9 else [0.0, 1.0, 0.0])
        m1 /= np.linalg.norm(m1)
        m2 = np.cross(ell_b, m1)
        g = self._rng.normal(0.0, sigma / np.sqrt(2.0), 2)
        return g[0] * m1 + g[1] * m2

    def measure(self, r: np.ndarray, R_j: np.ndarray, nlos: bool = False) -> tuple[float, np.ndarray]:
        """One sample: (d (8), b (9)) for true relative position r (3,) and follower attitude R_j; nlos: direct
        path blocked (adds the D52 non-line-of-sight errors; no extra random draws when they are zero)."""
        d = float(np.linalg.norm(r)) + float(self._rng.normal(0.0, self.range_sigma))
        phi = self.bias + self.direction_noise(r, R_j)
        if nlos:
            d += self.nlos_range_bias
            if self.nlos_dir_sigma > 0.0:
                phi = phi + self.direction_noise(r, R_j, self.nlos_dir_sigma)
        b = direction(r, R_j, phi)
        return d, b
