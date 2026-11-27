"""Visibility of the leader to the follower's camera: sigma_j(t) of the paper draft, Sec. III-F, eq. (7).

[Ours] sigma_j(t) = 1 when the camera provides the feature, 0 when it does not. The cause is not modelled in the
draft; in simulation it comes from a visibility model with the common interface

    visible(t, p_j=None, R_j=None, q_i=None) -> bool

so that the simulator does not change between scenarios (D51):
- Scenario A (this module): timetables, for controlled gap lengths (theorem tests and sweeps).
    GapSchedule        first visible period, then n_gaps cycles of (hidden T_u, visible T_s)
    RandomGapSchedule  hidden and visible lengths drawn uniformly from given ranges (Monte Carlo), seeded
- Scenario B (D52): GeometricVisibility, line of sight against the obstacles of `sim.world` and the camera field
  of view; uses p_j, R_j, q_i. Also gives `obstructed(p_j, q_i)` (direct path blocked, for the UWB option).

Intervals are right-open: hidden on [t_start, t_end). Times in s.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class _IntervalSchedule:
    """Shared logic: a sorted list of hidden intervals [(start, end), ...]."""

    hidden: list[tuple[float, float]]

    def visible(self, t: float, p_j=None, R_j=None, q_i=None) -> bool:
        for a, b in self.hidden:
            if a <= t < b:
                return False
            if t < a:
                break
        return True

    def hidden_lengths(self) -> np.ndarray:
        return np.array([b - a for a, b in self.hidden])

    def visible_lengths(self) -> np.ndarray:
        """Lengths of the visible periods between hidden intervals (not the first or the last open one)."""
        return np.array([self.hidden[k + 1][0] - self.hidden[k][1] for k in range(len(self.hidden) - 1)])


@dataclass
class GapSchedule(_IntervalSchedule):
    """Visible for t_first, then n_gaps x (hidden t_hidden, visible t_visible), then visible for ever."""

    t_first: float
    t_hidden: float
    t_visible: float
    n_gaps: int
    hidden: list = field(init=False)

    def __post_init__(self):
        if min(self.t_first, self.t_hidden, self.t_visible) < 0 or self.n_gaps < 0:
            raise ValueError("times and n_gaps must be non-negative")
        period = self.t_hidden + self.t_visible
        self.hidden = [(self.t_first + k * period, self.t_first + k * period + self.t_hidden)
                       for k in range(self.n_gaps)]

    @property
    def t_end(self) -> float:
        """End of the last visible period of the cycle."""
        return self.t_first + self.n_gaps * (self.t_hidden + self.t_visible)


@dataclass
class RandomGapSchedule(_IntervalSchedule):
    """Visible for t_first, then until t_final: hidden ~ U(hidden_range), visible ~ U(visible_range)."""

    t_first: float
    t_final: float
    hidden_range: tuple[float, float]
    visible_range: tuple[float, float]
    seed: int = 0
    hidden: list = field(init=False)

    def __post_init__(self):
        lo_h, hi_h = self.hidden_range
        lo_v, hi_v = self.visible_range
        if not (0 <= lo_h <= hi_h and 0 < lo_v <= hi_v):
            raise ValueError("ranges must satisfy 0 <= lo <= hi (visible lo > 0)")
        rng = np.random.default_rng(self.seed)
        t, self.hidden = self.t_first, []
        while t < self.t_final:
            th = rng.uniform(lo_h, hi_h)
            self.hidden.append((t, min(t + th, self.t_final)))
            t += th + rng.uniform(lo_v, hi_v)


@dataclass(frozen=True)
class AlwaysVisible:
    """The base paper's assumption (sigma_j = 1): reference runs with full visibility (D50)."""

    def visible(self, t: float, p_j=None, R_j=None, q_i=None) -> bool:
        return True


@dataclass(frozen=True)
class GeometricVisibility:
    """[Eng] D52, scenario B: sigma_j = 1 iff the marker is inside the camera's field of view AND the segment from
    the camera to the marker is clear of every obstacle grown by the marker radius.

    Field of view: c = R_j^T (q_i - p_j) is the marker in the camera (body) frame, optical axis = body x
    (`docs/equation_map.md` §2). In view iff c_x > 0, |atan2(c_y, c_x)| <= fov_h / 2, |atan2(c_z, c_x)| <= fov_v / 2.
    The camera sits at the follower's centre p_j. world: `sim.world.World`; angles in rad.
    """

    world: object
    fov_h: float = np.deg2rad(90.0)
    fov_v: float = np.deg2rad(70.0)
    margin: float = 0.1

    def in_view(self, p_j, R_j, q_i) -> bool:
        c = np.asarray(R_j, float).T @ (np.asarray(q_i, float) - np.asarray(p_j, float))
        return bool(c[0] > 0.0 and abs(np.arctan2(c[1], c[0])) <= self.fov_h / 2
                    and abs(np.arctan2(c[2], c[0])) <= self.fov_v / 2)

    def obstructed(self, p_j, q_i) -> bool:
        """Direct path blocked (no margin): used for the UWB non-line-of-sight option (D52 (4))."""
        return self.world.segment_obstructed(p_j, q_i, 0.0)

    def visible(self, t: float, p_j=None, R_j=None, q_i=None) -> bool:
        if p_j is None or R_j is None or q_i is None:
            raise ValueError("GeometricVisibility needs p_j, R_j and q_i")
        return self.in_view(p_j, R_j, q_i) and not self.world.segment_obstructed(p_j, q_i, self.margin)


def hidden_intervals(t: np.ndarray, visible: np.ndarray) -> list[tuple[float, float]]:
    """Hidden intervals [(start, end), ...] of a sampled visibility record (end = first visible sample after)."""
    t, hid = np.asarray(t), ~np.asarray(visible, bool)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], hid.astype(int), [0]])))
    return [(float(t[a]), float(t[b]) if b < len(t) else float(t[-1])) for a, b in zip(edges[::2], edges[1::2])]
