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
class WaypointLeader:
    """[Eng] D52: scenario B leader route, level flight through 2-D waypoints at constant speed.

    Straight lines between waypoints, each corner replaced by a circular arc of radius rho tangent to both lines
    (a fillet). With u_in, u_out the unit directions before and after waypoint P_k and theta the signed turn angle,
        tangent distance d_k = rho tan(|theta| / 2),  arc length rho |theta|,
        arc centre C = P_k - d_k u_in + rho n,  n = left normal of u_in for a left turn (theta > 0), else right.
    On a line: p = A + s u, v = V u, a = 0. On an arc (angle phi = s / rho travelled from its start A):
        p = C + Rot(sgn(theta) phi)(A - C),  v = V Rot(sgn(theta) phi) u_in,  a = (V / rho)^2 (C - p),
    so ||v|| = V everywhere and ||a|| = V^2 / rho on arcs (accel_bound, zeta_i of Assumption 1).
    p is C^1 (a jumps at line/arc junctions, bounded). After the last waypoint the leader flies straight on.
    waypoints: (N, 2) m, inertial x-y; altitude: m; speed V: m/s; turn_radius rho: m.
    """

    waypoints: np.ndarray
    altitude: float
    speed: float
    turn_radius: float

    def __post_init__(self):
        P = np.asarray(self.waypoints, float)
        if P.ndim != 2 or P.shape[1] != 2 or len(P) < 2:
            raise ValueError("waypoints must have shape (N, 2), N >= 2")
        if self.speed <= 0 or self.turn_radius <= 0:
            raise ValueError("speed and turn_radius must be > 0")
        object.__setattr__(self, "waypoints", P)
        seg = np.diff(P, axis=0)
        L = np.linalg.norm(seg, axis=1)
        if np.any(L < 1e-9):
            raise ValueError("repeated waypoint")
        u = seg / L[:, None]
        theta = np.zeros(len(P))                                   # turn angle at each waypoint (0 at the ends)
        for k in range(1, len(P) - 1):
            theta[k] = np.arctan2(u[k - 1][0] * u[k][1] - u[k - 1][1] * u[k][0], u[k - 1] @ u[k])
        d = self.turn_radius * np.tan(np.abs(theta) / 2)
        if np.any(d[:-1] + d[1:] > L + 1e-9):
            raise ValueError("turn_radius too large for the waypoint spacing (fillets overlap)")
        prims, s0 = [], 0.0                                        # (kind, s_start, length, data)
        for k in range(len(P) - 1):
            A = P[k] + d[k] * u[k]
            length = L[k] - d[k] - d[k + 1] if k < len(P) - 2 else np.inf
            prims.append(("line", s0, length, (A, u[k])))
            s0 += length
            if k < len(P) - 2 and abs(theta[k + 1]) > 1e-12:
                sg = np.sign(theta[k + 1])
                A = P[k + 1] - d[k + 1] * u[k]
                n = sg * np.array([-u[k][1], u[k][0]])
                arc = self.turn_radius * abs(theta[k + 1])
                prims.append(("arc", s0, arc, (A, A + self.turn_radius * n, u[k], sg)))
                s0 += arc
        object.__setattr__(self, "_prims", tuple(prims))
        object.__setattr__(self, "_has_turn", bool(np.any(np.abs(theta) > 1e-12)))

    @property
    def accel_bound(self) -> float:
        return self.speed ** 2 / self.turn_radius if self._has_turn else 0.0

    def at_arc_length(self, s: float):
        """(p, v, a) at arc length s along the route (s < 0 extends the first line backwards)."""
        V, rho = self.speed, self.turn_radius
        prim = self._prims[0]
        for q in self._prims:
            if s >= q[1]:
                prim = q
            else:
                break
        kind, s_start, _, data = prim
        sigma = s - s_start
        if kind == "line":
            A, u = data
            p2, v2, a2 = A + sigma * u, V * u, np.zeros(2)
        else:
            A, C, u_in, sg = data
            phi = sg * sigma / rho
            c, s_ = np.cos(phi), np.sin(phi)
            rot = np.array([[c, -s_], [s_, c]])
            p2 = C + rot @ (A - C)
            v2 = V * (rot @ u_in)
            a2 = (V / rho) ** 2 * (C - p2)
        return (np.array([p2[0], p2[1], self.altitude]), np.array([v2[0], v2[1], 0.0]),
                np.array([a2[0], a2[1], 0.0]))

    def state(self, t: float):
        return self.at_arc_length(self.speed * t)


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
