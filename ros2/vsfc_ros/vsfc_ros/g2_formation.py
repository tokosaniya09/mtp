"""G2: leader + two followers in PX4 SITL + Gazebo; the followers fly the paper's outer loop with exact sensing
(the Python 'always' method) (docs/gazebo_plan.md, step G2) [Eng].

One node flies all three vehicles (one clock, one state machine):
  leader     PX4 instance 1 (/px4_1), position setpoints with velocity and acceleration feed-forward along the
             scenario-A leader of the Python runs (ManoeuvringLeader, zeta 0.2 m/s^2, seed), as in run_phase2.py
  follower j PX4 instance j (/px4_j), j = 2, 3: attitude + thrust from our side (G-1 (a)):
               e, v_ij      eq. (3)-(4) via relative_state (src/vsfc, unchanged), exact camera: e from Gazebo's true
                            poses, e_dot = v_ij / x* from PX4's velocity estimates [Eng]
               observer     eq. (6) (AdaptiveVelocityObserver, unchanged), integrated between control samples by RK4
                            with 1 ms sub-steps and inputs held; its thrust input is the follower's measured
                            acceleration a_j (PX4 estimate) as m_j (g e3 - a_j), since m v_dot = -f_T R e3 + m g e3 (1)
               controller   mu = policy(W_a, [e, v_hat]) (25), the paper's learned weights (results/phase1_5)
               vehicle      [Eng] mass scaling: the x500 (2.064 kg) gets mu_x = (m_x500 / m_j) mu, so it accelerates
                            as the paper's vehicle j would (plan §6); D30 thrust_mapping with m_x500, then the x500
                            rotor thrust model (G1, D91) -> PX4 normalized thrust
Frames: world NED = Gazebo world (ENU) re-ordered; the Python frame (z down, A12) is shifted up by `alt`
(world = python + [0, 0, -alt]) so the descending leader stays airborne; relative quantities are unchanged.
Clock: Gazebo simulation time from the pose messages (not wall time, not PX4 timestamps; G-OQ1).
Sequence: take off to the start points -> hold -> pre-roll t in [-t_pre, 0) (constant-velocity lead-in, followers on
their slots, all under PX4 position control) -> t in [0, T): main run (followers on our controller; starts in
formation, as run_phase2.py) -> hold -> land. Writes <out_dir>/g2_seed<seed>.npz.

Spawn points for sitl_stack.sh:  python3 -m vsfc_ros.g2_formation --spawn [--seed 100]
Run:  ros2 run vsfc_ros g2_formation --ros-args -p seed:=100 -p out_dir:=/path
"""

from __future__ import annotations

import math
import os
import sys
import threading
from pathlib import Path

import numpy as np


def _add_repo_paths() -> Path:
    """Make src/vsfc and scripts/ importable: $VSFC_ROOT, else the repo found from this file's real location."""
    root = Path(os.environ.get("VSFC_ROOT") or Path(os.path.realpath(__file__)).parents[3])
    for p in (root / "src", root / "scripts"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    return root


ROOT = _add_repo_paths()
from vsfc.config import load_case_study                       # noqa: E402
from vsfc.controllers.thrust_mapping import thrust_mapping    # noqa: E402  D30
from vsfc.dynamics import E3                                  # noqa: E402
from vsfc.leader_follower import relative_state               # noqa: E402  eqs. (3)-(4)
from vsfc.observer import AdaptiveVelocityObserver            # noqa: E402  eq. (6)
from vsfc.rl.offpolicy_irl import policy                      # noqa: E402  eq. (25)
from vsfc.sim.leaders import ManoeuvringLeader                # noqa: E402

LEADER_INSTANCE = 1
FOLLOWER_INSTANCE = {2: 2, 3: 3}                              # follower id -> PX4 instance


class Mission:
    """Geometry and references of one G2 run (no ROS): leader, slots, start points, frames."""

    def __init__(self, seed: int = 100, zeta: float = 0.2, t_pre: float = 8.0, alt: float = 30.0):
        self.case = load_case_study()
        c = self.case
        self.seed, self.zeta = int(seed), float(zeta)
        self.g = c.g
        self.leader = ManoeuvringLeader.random(c.leader.p0, c.leader.velocity, zeta, seed=seed)
        self.h_i = np.asarray(c.leader.sphere_offset, float)
        self.followers = {f.id: f for f in c.followers}
        self.t_pre, self.W = float(t_pre), np.array([0.0, 0.0, -float(alt)])
        self.p0, self.v0, _ = self.leader.state(0.0)

    def leader_ref(self, t: float):
        """Python-frame leader (p, v, a) at t; constant-velocity lead-in for t < 0."""
        if t < 0.0:
            return self.p0 + self.v0 * t, self.v0.copy(), np.zeros(3)
        return self.leader.state(t)

    def slot_offset(self, j: int) -> np.ndarray:
        """p_j - p_i in formation (e = 0): h_i - x* s*  (CascadeSystem.initial_state)."""
        f = self.followers[j]
        return self.h_i - f.x_star * f.s_star

    def world_ref(self, who, t: float):
        """World-NED (p, v, a) reference of the leader ('L') or of follower j's slot at t."""
        p, v, a = self.leader_ref(t)
        if who != "L":
            p = p + self.slot_offset(who)
        return p + self.W, v, a

    def start_points(self) -> dict:
        return {who: self.world_ref(who, -self.t_pre)[0] for who in ("L", 2, 3)}

    def spawn_enu(self) -> str:
        """Gazebo spawn poses 'east,north;...' for instances 1, 2, 3 (on the ground under the start points)."""
        sp = self.start_points()
        return ";".join(f"{sp[w][1]:.3f},{sp[w][0]:.3f}" for w in ("L", 2, 3))


class FollowerController:
    """Exact-sensing 'always' controller of follower j: observer (6) + policy (25) + mass scaling + D30 + thrust model."""

    def __init__(self, mission: Mission, j: int, m_vehicle: float, thrust_model):
        from train_outer_loop import build_problem                        # scripts/ (paper controller problem)
        f = mission.followers[j]
        self.f, self.j, self.g, self.h_i = f, j, mission.g, mission.h_i
        self.problem = build_problem(mission.case, f)
        self.W_a = np.load(ROOT / "results" / "phase1_5" / f"weights_f{j}.npz")["W_a"]
        self.observer = AdaptiveVelocityObserver.from_config(f, mission.g)
        self.m_j, self.m_v = float(f.mass), float(m_vehicle)
        self.thrust_model = thrust_model
        self.z = None
        self.held = None            # (e, e_dot, thrust) used to integrate the observer up to the next sample

    def start(self, e0: np.ndarray) -> None:
        """Observer initial state as in the Python runs: e_hat = e(0), v_hat = 0, zeta_hat = 0 (A19)."""
        self.z = np.concatenate([np.asarray(e0, float), np.zeros(3), [0.0]])

    def integrate(self, dt: float, h: float = 1e-3) -> None:
        """RK4 of eq. (6) over dt with the held inputs."""
        if self.held is None or dt <= 0.0:
            return
        e, ed, thr = self.held
        n = max(1, int(math.ceil(dt / h)))
        hh = dt / n
        f = lambda z: self.observer.derivatives(z, e, ed, thr)                  # noqa: E731
        for _ in range(n):
            k1 = f(self.z); k2 = f(self.z + 0.5 * hh * k1); k3 = f(self.z + 0.5 * hh * k2); k4 = f(self.z + hh * k3)
            self.z = self.z + hh / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    def step(self, p_i, v_i, p_j, v_j, a_j, **_):
        """One control sample. Returns a dict of the command and the signals to log."""
        f = self.f
        e, v_ij = relative_state(p_i, v_i, self.h_i, p_j, v_j, f.x_star, f.s_star)
        e_dot = v_ij / f.x_star
        thrust = self.m_j * (self.g * E3 - np.asarray(a_j, float))             # equivalent thrust of vehicle j
        self.held = (e, e_dot, thrust)
        mu = np.asarray(policy(self.problem, self.W_a, np.concatenate([e, self.z[3:6]])), float)
        mu_v = (self.m_v / self.m_j) * mu                                       # [Eng] mass scaling
        f_T, theta_r = thrust_mapping(mu_v, self.m_v, self.g, 0.0)              # D30
        return {"e": e, "v_ij": v_ij, "mu": mu, "mu_v": mu_v, "f_T": f_T, "theta_r": theta_r,
                "u": self.thrust_model.throttle(f_T), "z": self.z.copy()}


def main(args=None):
    argv = sys.argv[1:] if args is None else list(args)
    if "--spawn" in argv:                                   # no ROS needed: print spawn poses for sitl_stack.sh
        seed = int(argv[argv.index("--seed") + 1]) if "--seed" in argv else 100
        print(Mission(seed=seed).spawn_enu())
        return 0
    from vsfc_ros.g2_node import run
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
