"""Kinematic leader trajectories (A19: leader attitude not modelled; h_i constant in the inertial frame).

Each leader exposes `state(t) -> (p, v, a)` (inertial, (3,) each) and `accel_bound` (zeta_i, m/s^2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConstantVelocityLeader:
    """[Paper] Sec. VI: p_1(t) = p0 + velocity t. Acceleration is zero (A23)."""

    p0: np.ndarray
    velocity: np.ndarray

    @classmethod
    def from_config(cls, leader) -> "ConstantVelocityLeader":
        return cls(p0=leader.p0, velocity=leader.velocity)

    @property
    def accel_bound(self) -> float:
        return 0.0

    def state(self, t: float):
        return self.p0 + self.velocity * t, self.velocity.copy(), np.zeros(3)


@dataclass(frozen=True)
class ManoeuvringLeader:
    """[Eng] D50: gently manoeuvring leader for Phase 2 (turns and speed changes around a nominal velocity).

    Per axis k, a sum of sinusoids in the acceleration (closed form, so p, v, a are exact and consistent):
        a_k(t) = sum_n c_kn sin(w_kn t + phi_kn)
        v_k(t) = v0_k - sum_n (c_kn / w_kn) cos(w_kn t + phi_kn)                  (mean velocity v0)
        p_k(t) = p0_k + v0_k t - sum_n (c_kn / w_kn^2) [sin(w_kn t + phi_kn) - sin(phi_kn)]
    Bound: ||a|| <= sqrt(sum_k (sum_n |c_kn|)^2) = accel_bound (zeta_i of Assumption 1).
    Arrays c, w, phi have shape (3, n_terms); w in rad/s.
    """

    p0: np.ndarray
    v0: np.ndarray
    c: np.ndarray
    w: np.ndarray
    phi: np.ndarray

    @classmethod
    def random(cls, p0, v0, zeta: float, seed: int, n_terms: int = 2,
               freq_range_hz: tuple[float, float] = (0.03, 0.15)) -> "ManoeuvringLeader":
        """Random gentle manoeuvre with ||a(t)|| <= zeta for all t (each axis gets zeta / sqrt(3))."""
        rng = np.random.default_rng(seed)
        w = 2 * np.pi * rng.uniform(*freq_range_hz, (3, n_terms))
        phi = rng.uniform(0, 2 * np.pi, (3, n_terms))
        c = rng.uniform(0.5, 1.0, (3, n_terms)) * rng.choice([-1.0, 1.0], (3, n_terms))
        c *= (zeta / np.sqrt(3)) / np.abs(c).sum(axis=1, keepdims=True)
        return cls(np.asarray(p0, float), np.asarray(v0, float), c, w, phi)

    @property
    def accel_bound(self) -> float:
        return float(np.linalg.norm(np.abs(self.c).sum(axis=1)))

    def state(self, t: float):
        arg = self.w * t + self.phi
        a = (self.c * np.sin(arg)).sum(axis=1)
        v = self.v0 - (self.c / self.w * np.cos(arg)).sum(axis=1)
        p = self.p0 + self.v0 * t - (self.c / self.w ** 2 * (np.sin(arg) - np.sin(self.phi))).sum(axis=1)
        return p, v, a


@dataclass(frozen=True)
class SinusoidalLeader:
    """[Eng] test trajectory, not in the paper: p(t) = p0 + velocity t + amp * sin(omega t).

    Exercises the observer's adaptive term (A23). ||v_dot|| <= ||amp|| omega^2.
    """

    p0: np.ndarray
    velocity: np.ndarray
    amp: np.ndarray
    omega: float

    @property
    def accel_bound(self) -> float:
        return float(np.linalg.norm(self.amp)) * self.omega ** 2

    def state(self, t: float):
        s, c = np.sin(self.omega * t), np.cos(self.omega * t)
        p = self.p0 + self.velocity * t + self.amp * s
        v = self.velocity + self.amp * self.omega * c
        a = -self.amp * self.omega ** 2 * s
        return p, v, a
