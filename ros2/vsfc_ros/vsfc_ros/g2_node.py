"""ROS 2 node of G2 (see g2_formation.py for the method and the frames) [Eng].

State machine (one 50 Hz timer, mission clock = Gazebo simulation time):
  takeoff   all three: offboard position mode, fly to the start points; arm + mode switch repeated each second
  settle    all within 0.3 m of their start points and slower than 0.2 m/s for `hold_s`; the offset between each
            PX4 local frame and the world (Gazebo truth - PX4 estimate) is averaged here and used for setpoints
  preroll   t in [-t_pre, 0): leader lead-in, followers on their slots, all PX4 position control with feed-forward
  main      t in [0, T): leader on the scenario-A route; followers on the paper controller (attitude + thrust)
  hold      3 s position hold where each vehicle is, then auto-land; the log is written when all are disarmed
  abort     if a follower's formation error exceeds `abort_m` or its tilt `abort_tilt_deg`: hold, then land
G3 (parameter method != 'exact'): the followers run g3_follower.G3FollowerController (noisy camera, UWB, gaps by the
scenario's timetable, our estimator or the Kalman baseline); everything else is the same. Output
g3_<scenario>_<method>_seed<seed>.npz.
"""

from __future__ import annotations

import math
import threading
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node

from px4_msgs.msg import (OffboardControlMode, TrajectorySetpoint, VehicleAttitude, VehicleAttitudeSetpoint,
                          VehicleCommand, VehicleLocalPosition, VehicleStatus)

from vsfc_ros import px4_io as io
from vsfc_ros.g2_formation import FOLLOWER_INSTANCE, LEADER_INSTANCE, FollowerController, Mission


class Vehicle:
    """ROS interface of one PX4 instance (namespace /px4_<i>, MAVLink system id i + 1)."""

    def __init__(self, node: Node, instance: int, name: str):
        self.node, self.instance, self.name, self.sysid = node, instance, name, instance + 1
        ns, q = f"/px4_{instance}", io.PX4_QOS
        self.pub_mode = node.create_publisher(OffboardControlMode, ns + io.TOPIC_OFFBOARD_MODE, q)
        self.pub_traj = node.create_publisher(TrajectorySetpoint, ns + io.TOPIC_TRAJECTORY_SP, q)
        self.pub_att = node.create_publisher(VehicleAttitudeSetpoint, ns + io.TOPIC_ATTITUDE_SP, q)
        self.pub_cmd = node.create_publisher(VehicleCommand, ns + io.TOPIC_VEHICLE_COMMAND, q)
        node.create_subscription(VehicleLocalPosition, ns + io.TOPIC_LOCAL_POSITION, self._lpos, q)
        node.create_subscription(VehicleStatus, ns + io.TOPIC_STATUS, self._status, q)
        node.create_subscription(VehicleAttitude, ns + io.TOPIC_ATTITUDE, self._att, q)
        self.lpos, self.nav_state, self.armed, self.euler = None, -1, False, np.zeros(3)
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self.offset = None              # world NED - PX4 local NED (m), set in 'settle'
        self.gz_name = f"x500_{instance}"

    def _lpos(self, m):
        self.lpos = m

    def _status(self, m):
        self.nav_state, self.armed = int(m.nav_state), int(m.arming_state) == io.ARMING_STATE_ARMED

    def _att(self, m):
        self.euler = io.quaternion_to_euler_zyx(m.q)
        self.q = np.array(m.q, float)

    @property
    def p_local(self):
        m = self.lpos
        return np.array([m.x, m.y, m.z], float)

    @property
    def v(self):
        m = self.lpos
        return np.array([m.vx, m.vy, m.vz], float)

    @property
    def a(self):
        m = self.lpos
        return np.array([m.ax, m.ay, m.az], float)

    def heartbeat(self, attitude: bool = False):
        self.pub_mode.publish(io.offboard_mode_msg(OffboardControlMode, self.node, position=not attitude,
                                                   attitude=attitude))

    def position_sp(self, p_world, v=None, a=None):
        """Position setpoint given in world NED (converted with the measured frame offset); optional feed-forward."""
        off = self.offset if self.offset is not None else np.zeros(3)
        sp = TrajectorySetpoint()
        sp.timestamp = io.timestamp_us(self.node)
        sp.position = [float(c) for c in (np.asarray(p_world, float) - off)]
        sp.velocity = [float(c) for c in v] if v is not None else [math.nan] * 3
        sp.acceleration = [float(c) for c in a] if a is not None else [math.nan] * 3
        sp.jerk = [math.nan] * 3
        sp.yaw, sp.yawspeed = 0.0, math.nan
        self.pub_traj.publish(sp)

    def attitude_sp(self, theta_r, u):
        att = VehicleAttitudeSetpoint()
        att.timestamp = io.timestamp_us(self.node)
        att.q_d = [float(c) for c in io.euler_zyx_to_quaternion(theta_r)]
        att.thrust_body = [0.0, 0.0, -float(u)]
        att.yaw_sp_move_rate = 0.0
        self.pub_att.publish(att)

    def command(self, command, p1=0.0, p2=0.0):
        m = io.vehicle_command_msg(VehicleCommand, self.node, command, p1, p2)
        m.target_system = self.sysid
        self.pub_cmd.publish(m)

    @property
    def in_offboard(self):
        return self.armed and self.nav_state == io.NAV_STATE_OFFBOARD


class GroundTruth:
    """Latest Gazebo model positions (world NED) and the simulation time, from /world/default/pose/info."""

    def __init__(self, names):
        from gz.msgs10.pose_v_pb2 import Pose_V
        from gz.transport13 import Node as GzNode
        self.names, self.lock = set(names), threading.Lock()
        self.pos, self.stamp = {}, None
        self._node = GzNode()
        if not self._node.subscribe(Pose_V, "/world/default/pose/info", self._cb):
            raise RuntimeError("cannot subscribe to /world/default/pose/info")

    def _cb(self, msg):
        pos = {p.name: np.array([p.position.y, p.position.x, -p.position.z]) for p in msg.pose if p.name in self.names}
        with self.lock:                     # ENU -> NED: north = y, east = x, down = -z
            self.pos.update(pos)
            self.stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nsec

    def get(self):
        with self.lock:
            return dict(self.pos), self.stamp


class G2Node(Node):
    def __init__(self):
        super().__init__("g2_formation")
        P = lambda n, d: self.declare_parameter(n, d).value                     # noqa: E731
        self.seed = int(P("seed", 100))
        self.T = float(P("T", 50.0))
        self.out_dir = Path(P("out_dir", "/tmp/g2"))
        self.hold_s = float(P("hold_s", 3.0))
        self.abort_m = float(P("abort_m", 3.0))
        self.abort_tilt = math.radians(float(P("abort_tilt_deg", 35.0)))
        self.rate = float(P("rate", 50.0))
        self.mission = Mission(seed=self.seed, zeta=float(P("zeta", 0.2)), t_pre=float(P("t_pre", 8.0)),
                               alt=float(P("alt", 30.0)))
        self.lead = Vehicle(self, LEADER_INSTANCE, "L")
        self.fols = {j: Vehicle(self, i, j) for j, i in FOLLOWER_INSTANCE.items()}
        self.vehicles = [self.lead, *self.fols.values()]
        tm = io.RotorThrustModel()
        self.method = str(P("method", "exact"))         # 'exact' = G2; G3: 'always', 'ours_c1t', 'kf'
        self.scenario = str(P("scenario", "A5"))        # G3: 'A2', 'A5' (gap timetable) or 'always'
        self.cam_px = float(P("cam_px", 0.5))
        if self.method == "exact":
            self.ctrl = {j: FollowerController(self.mission, j, io.X500_MASS, tm) for j in self.fols}
            self.out_name = f"g2_seed{self.seed}.npz"
        else:
            from vsfc_ros.g3_follower import FollowerProcess          # one process per follower (E53)
            self.ctrl = {j: FollowerProcess(self.mission, j, io.X500_MASS, self.method, self.scenario,
                                            self.cam_px, self.T) for j in self.fols}
            self.out_name = f"g3_{self.scenario}_{self.method}_seed{self.seed}.npz"
            self.get_logger().info(f"G3: method {self.method}, scenario {self.scenario}, camera noise {self.cam_px} px, "
                                   "tau_c " + ", ".join(f"f{j} {c.tau_c:.2f} s" for j, c in self.ctrl.items()))
        self.truth = GroundTruth([v.gz_name for v in self.vehicles])
        self.starts = self.mission.start_points()
        self.state, self.ticks = "takeoff", 0
        self.tau0 = self.t_state = self.tau_last = None
        self.settle_since, self.offset_samples = None, {v.instance: [] for v in self.vehicles}
        self.cmd = {}                       # last follower command (re-sent when no new Gazebo sample arrived)
        self.log, self.prelog = [], []
        self.abort_reason = None
        self.create_timer(1.0 / self.rate, self._tick)
        self.get_logger().info(f"G2 seed {self.seed}: spawn {self.mission.spawn_enu()}; start points "
                               + ", ".join(f"{k}: {np.round(v, 2)}" for k, v in self.starts.items()))

    # -------------------------------------------------------------- helpers
    def _ref(self, v: Vehicle, t: float):
        return self.mission.world_ref("L" if v is self.lead else v.name, t)

    def _set_state(self, s: str, tau: float):
        self.get_logger().info(f"[{tau:8.2f} s sim] {self.state} -> {s}")
        self.state, self.t_state = s, tau

    # -------------------------------------------------------------- main loop
    def _tick(self):
        if any(v.lpos is None for v in self.vehicles):
            return
        truth, tau = self.truth.get()
        if tau is None or any(v.gz_name not in truth for v in self.vehicles):
            return
        self.ticks += 1
        s = self.state

        if s in ("takeoff", "settle"):
            for v in self.vehicles:
                if v.offset is None:        # first estimate on the ground: PX4's local frame starts at its spawn point
                    v.offset = truth[v.gz_name] - v.p_local
            for v in self.vehicles:
                v.heartbeat()
                v.position_sp(self.starts["L" if v is self.lead else v.name])
                if not v.in_offboard and self.ticks % int(self.rate) == 0:
                    v.command(io.CMD_DO_SET_MODE, 1.0, 6.0)
                    v.command(io.CMD_ARM_DISARM, 1.0)
            near = all(np.linalg.norm(truth[v.gz_name] - self.starts["L" if v is self.lead else v.name]) < 0.3
                       and np.linalg.norm(v.v) < 0.2 and v.in_offboard for v in self.vehicles)
            if s == "takeoff" and near:
                self._set_state("settle", tau)
                self.offset_samples = {v.instance: [] for v in self.vehicles}
            elif s == "settle":
                if not near:
                    self._set_state("takeoff", tau)
                    return
                for v in self.vehicles:
                    self.offset_samples[v.instance].append(truth[v.gz_name] - v.p_local)
                if tau - self.t_state >= self.hold_s:
                    for v in self.vehicles:
                        v.offset = np.mean(self.offset_samples[v.instance], axis=0)
                    self.get_logger().info("frame offsets world - PX4 local: " + ", ".join(
                        f"{v.name}: {np.round(v.offset, 3)}" for v in self.vehicles))
                    self.tau0 = tau
                    self._set_state("preroll", tau)
            return

        t = tau - self.tau0 - self.mission.t_pre if self.tau0 is not None else 0.0
        dt = tau - self.tau_last if self.tau_last is not None else 0.0
        new_sample = dt > 0.0

        if s == "preroll":
            for v in self.vehicles:
                v.heartbeat()
                v.position_sp(*self._ref(v, t))
            if new_sample or self.tau_last is None:   # lead-in log: how well PX4's position control sets up the team
                row = {"tau": tau, "t": t, "L_true": truth[self.lead.gz_name].copy(), "L_ref": self._ref(self.lead, t)[0]}
                for j, v in self.fols.items():
                    row[f"F{j}_true"] = truth[v.gz_name].copy()
                    row[f"F{j}_ref"] = self._ref(v, t)[0]
                    row[f"F{j}_e"] = self._measure(j, truth)[0]
                self.prelog.append(row)
                self.tau_last = tau
            if t >= 0.0:
                for j, v in self.fols.items():
                    e0, _ = self._measure(j, truth)
                    self.ctrl[j].start(e0)
                self._set_state("main", tau)
                self.tau_last = None
                self._main(truth, tau, t, 0.0, True)
                self.tau_last = tau
            return

        if s == "main":
            self._main(truth, tau, t, dt, new_sample)
            if new_sample:
                self.tau_last = tau
            if t >= self.T or self.abort_reason:
                if self.abort_reason:
                    self.get_logger().error(f"ABORT: {self.abort_reason}")
                self.hold_points = {v.instance: truth[v.gz_name].copy() for v in self.vehicles}
                self._set_state("hold", tau)
            return

        if s == "hold":
            for v in self.vehicles:
                v.heartbeat()
                v.position_sp(self.hold_points[v.instance])
            if tau - self.t_state >= 3.0:
                for v in self.vehicles:
                    v.command(io.CMD_NAV_LAND)
                self._set_state("land", tau)
            return

        if s == "land":
            if self.ticks % int(self.rate) == 0:
                for v in self.vehicles:
                    if v.nav_state == io.NAV_STATE_OFFBOARD:
                        v.command(io.CMD_NAV_LAND)
            if not any(v.armed for v in self.vehicles) or tau - self.t_state > 120.0:
                self._finish()

    def _measure(self, j, truth):
        """Exact camera: e from the true poses, v_ij from PX4's velocity estimates (world velocity = local)."""
        f = self.ctrl[j]
        p_i, p_j = truth[self.lead.gz_name] - self.mission.W, truth[self.fols[j].gz_name] - self.mission.W
        from vsfc.leader_follower import relative_state
        return relative_state(p_i, self.lead.v, f.h_i, p_j, self.fols[j].v, f.f.x_star, f.f.s_star)

    def _main(self, truth, tau, t, dt, new_sample):
        self.lead.heartbeat()
        self.lead.position_sp(*self._ref(self.lead, t))
        row = {"tau": tau, "t": t, "dt": dt, "new": new_sample,
               "L_true": truth[self.lead.gz_name].copy(), "L_ref": self._ref(self.lead, t)[0],
               "L_v": self.lead.v}
        inputs = {}
        for j, v in self.fols.items():                  # G3: both followers' requests go out before any answer
            if new_sample or j not in self.cmd:
                p_i, p_j = truth[self.lead.gz_name] - self.mission.W, truth[v.gz_name] - self.mission.W
                inputs[j] = ((p_i, self.lead.v, p_j, v.v, v.a), {"R_j": _rotation(v.q), "t": t})
                if hasattr(self.ctrl[j], "submit"):
                    self.ctrl[j].submit(*inputs[j][0], **inputs[j][1])
        for j, v in self.fols.items():
            c = self.ctrl[j]
            v.heartbeat(attitude=True)
            if j in inputs:
                c.integrate(dt)
                self.cmd[j] = c.step(*inputs[j][0], **inputs[j][1])
            cmd = self.cmd[j]
            v.attitude_sp(cmd["theta_r"], cmd["u"])
            fe = c.f.x_star * float(np.linalg.norm(cmd["e"]))
            tilt = math.acos(max(-1.0, min(1.0, math.cos(v.euler[0]) * math.cos(v.euler[1]))))
            if fe > self.abort_m:
                self.abort_reason = f"follower {j} formation error {fe:.2f} m > {self.abort_m} m at t = {t:.2f} s"
            if tilt > self.abort_tilt:
                self.abort_reason = f"follower {j} tilt {math.degrees(tilt):.1f} deg at t = {t:.2f} s"
            row.update({f"F{j}_true": truth[v.gz_name].copy(), f"F{j}_v": v.v, f"F{j}_a": v.a,
                        f"F{j}_euler": v.euler.copy(), f"F{j}_e": cmd["e"], f"F{j}_v_ij": cmd["v_ij"],
                        f"F{j}_z": cmd["z"], f"F{j}_mu": cmd["mu"], f"F{j}_mu_v": cmd["mu_v"],
                        f"F{j}_f_T": cmd["f_T"], f"F{j}_u": cmd["u"], f"F{j}_theta_r": cmd["theta_r"]})
            if "visible" in cmd:                                                # G3
                row.update({f"F{j}_visible": cmd["visible"], f"F{j}_e_c": cmd["e_c"], f"F{j}_i": cmd["i"],
                            f"F{j}_cpu": cmd.get("cpu", np.nan)})
        self.log.append(row)

    def _finish(self):
        for c in self.ctrl.values():
            if hasattr(c, "close"):
                c.close()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / self.out_name
        keys = self.log[0].keys() if self.log else []
        arrays = {k: np.array([r[k] for r in self.log]) for k in keys}
        if self.prelog:
            arrays.update({"pre_" + k: np.array([r[k] for r in self.prelog]) for k in self.prelog[0]})
        np.savez_compressed(path, **arrays, seed=self.seed, T=self.T, W=self.mission.W, h_i=self.mission.h_i,
                            abort=str(self.abort_reason or ""), method=self.method, scenario=self.scenario,
                            cam_px=self.cam_px,
                            offsets=np.array([v.offset for v in self.vehicles]))
        self.get_logger().info(f"wrote {len(self.log)} samples to {path}"
                               + (f" (ABORTED: {self.abort_reason})" if self.abort_reason else ""))
        raise SystemExit(0)


def _rotation(q):
    from vsfc_ros.g3_follower import quaternion_to_rotation
    return quaternion_to_rotation(q)


def run(args=None):
    rclpy.init(args=args)
    node = G2Node()
    try:
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0
