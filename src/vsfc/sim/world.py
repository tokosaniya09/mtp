"""Scenario B worlds (D51, D52): obstacles, line-of-sight tests and the two fixed worlds B1 (pillar field) and B2
(building). [Eng] throughout: the base paper has no obstacles; the paper draft's sigma_j(t) (eq. (7)) is computed
from this geometry by `sim.visibility.GeometricVisibility`.

Line of sight: the segment c(s) = a + s (b - a), s in [0, 1], from the follower's camera a = p_j to the leader's
marker centre b = q_i. It is blocked by an obstacle when the segment meets the obstacle grown by `margin`
(the marker radius for the camera, so the whole marker must be clear; 0 for the UWB direct path).

- Pillar (vertical cylinder, axis (c_x, c_y), radius R, from the ground z = 0 to height H). With rho = R + margin,
  the horizontal distance condition ||a_xy - c + s d_xy||^2 < rho^2 is a quadratic in s, so it holds on an
  interval (s1, s2); the height condition -margin <= a_z + s d_z <= H + margin is linear, another interval.
  Blocked iff the two intervals and [0, 1] overlap. (Exact for the grown cylinder with flat caps.)
- Box (axis-aligned, corners lo, hi): slab test on [lo - margin, hi + margin]. (Growing a box by a cube is slightly
  conservative at edges and corners compared with growing it by a sphere: stated [Eng] simplification.)

Clearance: signed distance from points to the obstacle surface (negative inside), for the closest-approach check
(the drones do not avoid obstacles, D52).

Frames: inertial, z up, metres.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from vsfc.sim.leaders import WaypointLeader

_EPS = 1e-12


def _overlap(lo1: float, hi1: float, lo2: float, hi2: float) -> tuple[float, float]:
    return max(lo1, lo2), min(hi1, hi2)


@dataclass(frozen=True)
class Pillar:
    """Vertical cylinder: centre (2,) m, radius m, height m (from z = 0)."""

    centre: np.ndarray
    radius: float
    height: float

    def segment_hits(self, a: np.ndarray, b: np.ndarray, margin: float = 0.0) -> bool:
        d = b - a
        w = a[:2] - self.centre
        rho = self.radius + margin
        A, B, C = d[0] ** 2 + d[1] ** 2, 2.0 * (w[0] * d[0] + w[1] * d[1]), w[0] ** 2 + w[1] ** 2 - rho ** 2
        if A < _EPS:                                            # vertical (or zero-length) segment
            if C >= 0.0:
                return False
            s_lo, s_hi = 0.0, 1.0
        else:
            disc = B * B - 4.0 * A * C
            if disc <= 0.0:
                return False
            r = np.sqrt(disc)
            s_lo, s_hi = _overlap((-B - r) / (2 * A), (-B + r) / (2 * A), 0.0, 1.0)
        z_lo, z_hi = -margin, self.height + margin
        if abs(d[2]) < _EPS:
            if not z_lo <= a[2] <= z_hi:
                return False
        else:
            t1, t2 = (z_lo - a[2]) / d[2], (z_hi - a[2]) / d[2]
            s_lo, s_hi = _overlap(s_lo, s_hi, min(t1, t2), max(t1, t2))
        return bool(s_lo <= s_hi)

    def clearance(self, pts: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(pts)
        r = np.linalg.norm(pts[:, :2] - self.centre, axis=1)
        dr = r - self.radius
        dz = np.maximum(-pts[:, 2], pts[:, 2] - self.height)
        outside = np.hypot(np.maximum(dr, 0.0), np.maximum(dz, 0.0))
        inside = np.maximum(dr, dz)                              # <= 0 when inside
        return np.where((dr > 0) | (dz > 0), outside, inside)


@dataclass(frozen=True)
class Box:
    """Axis-aligned box: lo (3,), hi (3,) m."""

    lo: np.ndarray
    hi: np.ndarray

    def segment_hits(self, a: np.ndarray, b: np.ndarray, margin: float = 0.0) -> bool:
        d = b - a
        s_lo, s_hi = 0.0, 1.0
        for k in range(3):
            lo, hi = self.lo[k] - margin, self.hi[k] + margin
            if abs(d[k]) < _EPS:
                if not lo <= a[k] <= hi:
                    return False
                continue
            t1, t2 = (lo - a[k]) / d[k], (hi - a[k]) / d[k]
            s_lo, s_hi = _overlap(s_lo, s_hi, min(t1, t2), max(t1, t2))
            if s_lo > s_hi:
                return False
        return True

    def clearance(self, pts: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(pts)
        q = np.maximum(self.lo - pts, pts - self.hi)             # per axis, > 0 outside that slab
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        return np.where(np.any(q > 0, axis=1), outside, q.max(axis=1))


@dataclass(frozen=True)
class World:
    obstacles: tuple

    def segment_obstructed(self, a, b, margin: float = 0.0) -> bool:
        a, b = np.asarray(a, float), np.asarray(b, float)
        return any(o.segment_hits(a, b, margin) for o in self.obstacles)

    def clearance(self, pts) -> np.ndarray:
        """(N,) signed distance from each point to the nearest obstacle surface, m (inf with no obstacles)."""
        pts = np.atleast_2d(np.asarray(pts, float))
        if not self.obstacles:
            return np.full(len(pts), np.inf)
        return np.min([o.clearance(pts) for o in self.obstacles], axis=0)


# ---------------- the two fixed worlds (D52) ----------------

# Nominal follower offsets from the leader p_j - p_i = h_i - Delta_ij (base paper Sec. VI, A10): f2, f3.
PAPER_OFFSETS = (np.array([-4.0, -1.0, 0.0]), np.array([-4.0, 1.0, 0.0]))

ALTITUDE, SPEED, TURN_RADIUS = 2.0, 0.75, 4.0          # [Eng] D52: level flight, base leader speed, 0.14 m/s^2 arcs
MARKER_RADIUS = 0.1                                    # [Eng] A9 sphere radius (config engineering.sphere_radius)


@dataclass(frozen=True)
class ScenarioB:
    name: str
    leader: WaypointLeader
    world: World
    notes: str = field(default="")


def nominal_paths(leader: WaypointLeader, offsets=PAPER_OFFSETS, T: float = 50.0, dt: float = 0.05):
    """Leader and nominal follower positions on [0, T]: (t (K,), [p_leader (K, 3), p_f (K, 3), ...])."""
    t = np.arange(0.0, T + dt / 2, dt)
    p = np.array([leader.state(tt)[0] for tt in t])
    return t, [p] + [p + o for o in offsets]


def scenario_b1(seed: int = 0, n_pillars: int = 10, radius: float = 0.25, height: float = 8.0,
                t_range: tuple[float, float] = (10.0, 45.0), x_offset: tuple[float, float] = (-3.0, -1.0),
                min_clearance: float = 0.6, offsets=PAPER_OFFSETS, _leader=None) -> ScenarioB:
    """B1 pillar field (D52): S-bend route north; pillars drawn (seeded) at leader point p_i(t) + (dx, 0),
    t ~ U(t_range), dx ~ U(x_offset), i.e. between the leader's and the followers' paths (followers 4 m to -x);
    a draw is rejected if its surface is closer than min_clearance to any nominal path. (_leader: another route,
    used by B1T.)"""
    leader = _leader or WaypointLeader(np.array([[0.0, -2.0], [0.0, 6.0], [3.0, 14.0], [3.0, 22.0], [0.0, 30.0],
                                                 [0.0, 40.0]]), ALTITUDE, SPEED, TURN_RADIUS)
    _, paths = nominal_paths(leader, offsets, T=60.0)
    lanes = np.vstack(paths)[:, :2]
    rng = np.random.default_rng(seed)
    pillars, tries = [], 0
    while len(pillars) < n_pillars:
        tries += 1
        if tries > 10000:
            raise RuntimeError("could not place the pillars; relax min_clearance or x_offset")
        c = leader.state(rng.uniform(*t_range))[0][:2] + np.array([rng.uniform(*x_offset), 0.0])
        if np.min(np.linalg.norm(lanes - c, axis=1)) - radius < min_clearance:
            continue
        if any(np.linalg.norm(c - q.centre) < 2 * radius for q in pillars):   # no overlapping pillars
            continue
        pillars.append(Pillar(c, radius, height))
    pillars.sort(key=lambda q: q.centre[1])
    return ScenarioB("B1", leader, World(tuple(pillars)), notes=f"pillar field, seed {seed}")


def scenario_b2(length: float = 8.0, y0: float = 8.0, x_range: tuple[float, float] = (-3.0, -1.0),
                height: float = 10.0) -> ScenarioB:
    """B2 building (D52): route north past a box between the leader's and the followers' paths, then a 20 deg turn
    east of north after the building. One long gap of about (length + 4 m * 1/4 + 2 * margin) / V."""
    leader = WaypointLeader(np.array([[0.0, -2.0], [0.0, 24.0], [4.0, 35.0]]), ALTITUDE, SPEED, TURN_RADIUS)
    box = Box(np.array([x_range[0], y0, 0.0]), np.array([x_range[1], y0 + length, height]))
    return ScenarioB("B2", leader, World((box,)), notes="building")


def scenario_b1t(seed: int = 0, n_pillars: int = 10, radius: float = 0.25, height: float = 8.0,
                 turn_radius: float = 3.0, **kw) -> ScenarioB:
    """B1T (D53): pillar field with the leader zig-zagging +-36.9 deg from north through the whole pillar section
    (arcs of radius 3 m: 0.19 m/s^2 <= zeta 0.2), so most gaps fall during a turn. Pillars as in B1."""
    leader = WaypointLeader(np.array([[0.0, -2.0], [0.0, 6.0], [3.0, 10.0], [0.0, 14.0], [3.0, 18.0], [0.0, 22.0],
                                      [3.0, 26.0], [0.0, 30.0], [0.0, 40.0]]), ALTITUDE, SPEED, turn_radius)
    sc = scenario_b1(seed, n_pillars, radius, height, **kw, _leader=leader)
    return ScenarioB("B1T", leader, sc.world, notes=f"pillar field, zig-zag route, seed {seed}")


def scenario_b2t(x_range: tuple[float, float] = (-1.9, -1.0), y_range: tuple[float, float] = (8.0, 19.0),
                 height: float = 10.0) -> ScenarioB:
    """B2T (D53): the leader jogs east and back (+-26.6 deg, arcs of radius 4 m) while it is behind a wall between
    the leader's and the followers' paths, so the whole jog happens during one long gap."""
    leader = WaypointLeader(np.array([[0.0, -2.0], [0.0, 9.0], [2.0, 13.0], [0.0, 17.0], [0.0, 40.0]]),
                            ALTITUDE, SPEED, TURN_RADIUS)
    wall = Box(np.array([x_range[0], y_range[0], 0.0]), np.array([x_range[1], y_range[1], height]))
    return ScenarioB("B2T", leader, World((wall,)), notes="wall, leader jogs while hidden")


SCENARIOS = {"B1": scenario_b1, "B2": scenario_b2, "B1T": scenario_b1t, "B2T": scenario_b2t}
