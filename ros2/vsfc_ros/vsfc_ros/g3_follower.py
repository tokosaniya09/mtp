"""G3 follower (docs/gazebo_plan.md, step G3) [Eng]: the Python Phase 2 method of one follower (sensors + estimator +
the paper's outer loop) driven by Gazebo truth and PX4 estimates instead of our plant model.

The method objects are built by `run_phase2.build` / `make_camera` with the same arguments and seeds as a Python run
(`run_phase2.py --scenario A --t-hidden <2|5> --follower j --seed s --methods <m> --cam-px 0.5 --cam-vel kf`), and
the per-step logic below is the body of `simulate_phase2` (src/vsfc/sim/phase2.py) without the plant:
  every 1 ms step i (t = i h, h = 1 ms, the same grid as Python, so UWB samples (every 50 steps), camera frames
  (every 33 steps) and the Kalman filter's discrete transition fall on the same steps and use the same noise):
    visibility (GapSchedule A2 / A5, or always) -> noisy camera (note 7 + note 8 filter) -> estimator.begin_step
    -> camera handover (ours, note 8 §7) -> camera frame to the Kalman filter (kf) -> UWB sample (eqs. (8)-(9))
    -> [controller, only at a Gazebo sample] -> RK4 of the estimator over [t, t + h]
  The true relative state is known only at Gazebo samples (~48 Hz): between samples e, v_ij, R_j and the follower's
  thrust vector are held (ZOH) [Eng]. Thrust vector = m_j (g e3 - a_j) with a_j PX4's acceleration estimate (as G2).
  The controller runs at each Gazebo sample (50 Hz; the G2 rate check showed < 1 mm effect) and is held in between.
Methods: 'always' (base observer, camera never lost), 'ours_c1t' (final method, D87), 'kf' (Kalman baseline, D72).
"""

from __future__ import annotations

import math

import numpy as np

from vsfc_ros.g2_formation import ROOT  # noqa: F401  (adds src/ and scripts/ to sys.path)
from vsfc.controllers.thrust_mapping import thrust_mapping    # noqa: E402  D30
from vsfc.dynamics import E3                                  # noqa: E402
from vsfc.leader_follower import relative_state               # noqa: E402  eqs. (3)-(4)

SCENARIO_T_HIDDEN = {"A2": 2.0, "A5": 5.0}
H = 1e-3


def quaternion_to_rotation(q) -> np.ndarray:
    """PX4 attitude quaternion [w, x, y, z] (FRD body -> NED) to R_j (body -> world), as vsfc euler_to_rotation."""
    w, x, y, z = (float(c) for c in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def method_args(scenario: str, j: int, seed: int, method: str, cam_px: float = 0.5, T: float = 50.0) -> list[str]:
    """run_phase2 command-line arguments of the Python twin of a G3 flight."""
    a = ["--scenario", "A", "--follower", str(j), "--seed", str(seed), "--methods", method, "--T", str(T)]
    if scenario != "always":
        a += ["--t-hidden", f"{SCENARIO_T_HIDDEN[scenario]:g}"]
    if cam_px > 0.0:
        a += ["--cam-px", f"{cam_px:g}", "--cam-vel", "kf"]
    return a


class G3FollowerController:
    """Same interface as g2_formation.FollowerController: start(e0, R_j), integrate(dt) (no-op here: stepping is
    done in step on the 1 ms grid), step(p_i, v_i, p_j, v_j, a_j, R_j=..., t=...) -> dict."""

    def __init__(self, mission, j: int, m_vehicle: float, thrust_model, method: str, scenario: str,
                 cam_px: float = 0.5, T: float = 50.0):
        from run_phase2 import build, make_camera, make_parser
        f = mission.followers[j]
        self.f, self.j, self.g, self.h_i = f, j, mission.g, mission.h_i
        self.method, self.scenario = method, scenario
        self.args = make_parser().parse_args(method_args(scenario, j, mission.seed, method, cam_px, T))
        if abs(self.args.zeta - mission.zeta) > 1e-12:
            raise ValueError("mission and Python twin use different leader acceleration bounds")
        ctrl, self.est, self.uwb, vis, self.tau_c = build(self.args, method, mission.case, f, None)
        if scenario == "always":
            from vsfc.sim.visibility import AlwaysVisible
            vis = AlwaysVisible()
        self.vis_model = vis
        self.outer = ctrl.outer                                   # mu = policy(W_a, delta) (25), paper weights
        self.camera = make_camera(self.args, mission.case, f)
        self.n_z = getattr(self.est, "n_states", 7)
        self.every_uwb = max(1, int(round(1.0 / (self.uwb.rate_hz * H))))
        self.m_j, self.m_v = float(f.mass), float(m_vehicle)
        self.thrust_model = thrust_model
        self.x_star, self.s_star = float(f.x_star), np.asarray(f.s_star, float)
        self.z = None
        self.i = None                                             # current 1 ms step index
        self.held = None                                          # (e, v_ij, R_j, thrust) from the last sample
        self.cam_on, self.vis, self.e_c, self.ed_c = False, True, None, None
        self.thrust_prev = None
        self.n_uwb = 0

    # ------------------------------------------------------------------ simulate_phase2, one step without the plant
    def _events(self, i: int) -> None:
        t = i * H
        e, v_ij, R_j, _ = self.held
        vis = bool(self.vis_model.visible(t))
        losing, new_frame = False, False
        if self.camera is None:
            self.e_c, self.ed_c = e, v_ij / self.x_star
        else:
            losing = self.cam_on and not vis
            if vis:
                new_frame = (self.camera.step(e, R_j, self.thrust_prev) if self.cam_on
                             else self.camera.start(e, R_j, self.z[3:6] / self.x_star))
                self.e_c, self.ed_c = self.camera.e_m, self.camera.e_dot_m
            self.cam_on = vis
        if self.n_z == 7:
            self.z = self.est.begin_step(t, vis, self.z, self.e_c if vis else None)
        else:
            self.z = self.est.begin_step(t, vis, self.z, self.e_c if vis else None, self.ed_c if vis else None)
        handover = getattr(self.est, "camera_handover", None)
        if self.camera is not None and losing and handover is not None:
            fs = self.camera.filter_state
            if fs is not None:
                self.z = handover(self.z, *fs)
        camera_frame = getattr(self.est, "camera_frame", None)
        if self.camera is not None and vis and new_frame and camera_frame is not None:
            self.z = camera_frame(self.z, self.camera.r_m, lambda r, R_j=R_j: self.camera.covariance(r, R_j))
        if i % self.every_uwb == 0:
            d, b = self.uwb.measure(self.x_star * (e + self.s_star), R_j)
            self.est.uwb_sample(d, b, R_j)
            self.n_uwb += 1
            after = getattr(self.est, "after_uwb", None)
            if after is not None:
                self.z = after(self.z)
        self.vis = vis

    def _integrate_step(self, i: int) -> None:
        """RK4 of the estimator over [i h, (i + 1) h], inputs held (camera frame / exact values, thrust)."""
        e, v_ij, _, thrust = self.held
        vis, e_c, ed_c, t = self.vis, self.e_c, self.ed_c, i * H
        if vis and self.camera is not None:
            f = lambda tt, z: self.est.derivatives(tt, z, e_c, ed_c, thrust)                  # noqa: E731
        elif vis:
            f = lambda tt, z: self.est.derivatives(tt, z, e, v_ij / self.x_star, thrust)      # noqa: E731
        else:
            f = lambda tt, z: self.est.derivatives(tt, z, None, None, thrust)                 # noqa: E731
        z = self.z
        k1 = f(t, z); k2 = f(t + H / 2, z + H / 2 * k1); k3 = f(t + H / 2, z + H / 2 * k2); k4 = f(t + H, z + H * k3)
        self.z = z + H / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.thrust_prev = thrust                                 # ZOH thrust of the step just ended (note 8 IMU)

    # ------------------------------------------------------------------ node interface
    def start(self, e0: np.ndarray) -> None:
        """Estimator initial state as in the Python runs (CascadeSystem.initial_state): e_hat = e(0), v_hat = 0,
        zeta_hat = 0, extra slots 0. The first step's events run in the first `step` call (t = 0)."""
        self.z = np.concatenate([np.asarray(e0, float), np.zeros(3), [0.0], np.zeros(self.n_z - 7)])
        self.i = None

    def integrate(self, dt: float, h: float = H) -> None:
        """Kept for the G2 node's call order; G3 advances on the 1 ms grid inside `step`."""
        return None

    def step(self, p_i, v_i, p_j, v_j, a_j, R_j=None, t: float = 0.0):
        f = self.f
        e, v_ij = relative_state(p_i, v_i, self.h_i, p_j, v_j, f.x_star, f.s_star)
        thrust = self.m_j * (self.g * E3 - np.asarray(a_j, float))             # equivalent thrust of vehicle j
        R_j = np.eye(3) if R_j is None else np.asarray(R_j, float)
        i_now = max(0, int(round(t / H)))
        if self.i is None:                                                     # t = 0: first step
            self.held = (e, v_ij, R_j, thrust)
            self.i = i_now
            self._events(self.i)
        else:
            advanced = self.i < i_now                                          # a sample within the same 1 ms
            while self.i < i_now:                                              # step only refreshes the held truth
                self._integrate_step(self.i)                                   # old sample held up to now
                self.i += 1
                if self.i < i_now:
                    self._events(self.i)
            self.held = (e, v_ij, R_j, thrust)                                 # fresh sample at step i_now
            if advanced:
                self._events(self.i)
        delta = self.est.delta(self.z, self.e_c if self.vis else None)
        mu = np.asarray(self.outer(delta), float)
        mu_v = (self.m_v / self.m_j) * mu                                       # [Eng] mass scaling (G2)
        f_T, theta_r = thrust_mapping(mu_v, self.m_v, self.g, 0.0)              # D30
        return {"e": e, "v_ij": v_ij, "mu": mu, "mu_v": mu_v, "f_T": f_T, "theta_r": theta_r,
                "u": self.thrust_model.throttle(f_T), "z": self.z.copy(), "visible": self.vis,
                "e_c": np.asarray(self.e_c, float).copy() if self.e_c is not None else np.full(3, math.nan),
                "i": self.i}


# ---------------------------------------------------------------------- one process per follower (E53) [Eng]
def _worker(conn, kw):
    """Child process: builds the mission and one G3FollowerController, then serves start / step requests."""
    import time
    from vsfc_ros.g2_formation import Mission
    from vsfc_ros.px4_io import RotorThrustModel
    mission = Mission(seed=kw["seed"], zeta=kw["zeta"], t_pre=kw["t_pre"], alt=kw["alt"])
    c = G3FollowerController(mission, kw["j"], kw["m_vehicle"], RotorThrustModel(), kw["method"], kw["scenario"],
                             kw["cam_px"], kw["T"])
    conn.send(("ready", float(c.tau_c), c.x_star, c.s_star, c.h_i))
    while True:
        msg = conn.recv()
        if msg[0] == "start":
            c.start(msg[1])
            conn.send("ok")
        elif msg[0] == "step":
            t0 = time.perf_counter()
            out = c.step(*msg[1], **msg[2])
            out["cpu"] = time.perf_counter() - t0
            conn.send(out)
        else:
            break


class _FollowerInfo:
    def __init__(self, x_star, s_star):
        self.x_star, self.s_star = float(x_star), np.asarray(s_star, float)


class FollowerProcess:
    """G3FollowerController in its own process (spawn), so the two followers run on separate cores and the ROS
    process stays free for its callbacks. Same interface as the controller, plus `submit` (send a step request
    without waiting): the node submits both followers' requests, then collects the answers with `step`."""

    def __init__(self, mission, j: int, m_vehicle: float, method: str, scenario: str, cam_px: float = 0.5,
                 T: float = 50.0):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        kw = {"seed": mission.seed, "zeta": mission.zeta, "t_pre": mission.t_pre, "alt": float(-mission.W[2]),
              "j": j, "m_vehicle": m_vehicle, "method": method, "scenario": scenario, "cam_px": cam_px, "T": T}
        self.proc = ctx.Process(target=_worker, args=(child, kw), daemon=True)
        self.proc.start()
        _, self.tau_c, x_star, s_star, self.h_i = self.conn.recv()
        self.f, self.j, self.pending = _FollowerInfo(x_star, s_star), j, False

    def start(self, e0) -> None:
        self.conn.send(("start", np.asarray(e0, float)))
        self.conn.recv()

    def integrate(self, dt: float, h: float = H) -> None:
        return None

    def submit(self, *args, **kw) -> None:
        self.conn.send(("step", args, kw))
        self.pending = True

    def step(self, *args, **kw):
        if not self.pending:
            self.submit(*args, **kw)
        self.pending = False
        return self.conn.recv()

    def close(self) -> None:
        try:
            self.conn.send(("stop",))
        except (BrokenPipeError, OSError):
            pass
        self.proc.join(timeout=2.0)
