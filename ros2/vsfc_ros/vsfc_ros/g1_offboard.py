"""G1: one x500 in PX4 offboard mode from a ROS 2 Python node (docs/gazebo_plan.md, step G1) [Eng].

Two modes, same reference so the logs can be compared:
  position  (G1a) PX4 flies the position loop; the node sends position setpoints (TrajectorySetpoint).
  attitude  (G1b) the node flies the position loop and sends attitude + thrust, the interface chosen in G-1 (a):
                  a PD law gives mu (N, NED) with m v_dot = -mu (eq. (1) with F = mu + m g e3, D14); D30's
                  thrust_mapping (src/vsfc, unchanged) gives (f_T, Theta_r); RotorThrustModel gives PX4's
                  normalized thrust. The PD law is only a test stand-in for the paper's outer loop (G2) [Eng].

Reference (NED, relative to the start point p0, held from the moment PX4 reports armed + offboard):
  phase 0  [0, T)    climb to 2.5 m at 0.5 m/s, then hover          (hover check)
  phase 1  [T, 2T)   step +1 m north                                 (horizontal step response)
  phase 2  [2T, 3T)  step 1 m up                                     (vertical step response)
  phase 3  [3T, 4T)  back to the hover point
  then PX4 auto-land; the node writes the CSV and exits once the vehicle is disarmed.

Run (SITL stack up, scripts/gazebo/sitl_stack.sh):
  ros2 run vsfc_ros g1_offboard --ros-args -p mode:=position -p out:=/path/g1_position.csv
"""

from __future__ import annotations

import csv
import math
import os
import sys
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node

from px4_msgs.msg import (OffboardControlMode, TrajectorySetpoint, VehicleAttitude, VehicleAttitudeSetpoint,
                          VehicleCommand, VehicleLocalPosition, VehicleStatus)

from vsfc_ros import px4_io as io


def _add_vsfc_to_path() -> None:
    """Make src/vsfc importable: $VSFC_SRC, else <repo>/src found from this file's real location."""
    src = os.environ.get("VSFC_SRC") or str(Path(os.path.realpath(__file__)).parents[3] / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


_add_vsfc_to_path()
from vsfc.controllers.thrust_mapping import thrust_mapping  # noqa: E402  [Eng] D30, unchanged


class G1Offboard(Node):
    COLUMNS = ["t", "t_px4", "phase", "sp_x", "sp_y", "sp_z", "x", "y", "z", "vx", "vy", "vz",
               "roll", "pitch", "yaw", "roll_r", "pitch_r", "f_T", "u", "mu_x", "mu_y", "mu_z", "nav_state", "armed"]

    def __init__(self):
        super().__init__("g1_offboard")
        self.mode = self.declare_parameter("mode", "position").value
        self.out = self.declare_parameter("out", "/tmp/g1.csv").value
        self.alt = float(self.declare_parameter("alt", 2.5).value)              # m
        self.step_x = float(self.declare_parameter("step_x", 1.0).value)        # m
        self.step_up = float(self.declare_parameter("step_up", 1.0).value)      # m
        self.phase_s = float(self.declare_parameter("phase_s", 15.0).value)     # s
        self.climb_rate = float(self.declare_parameter("climb_rate", 0.5).value)  # m/s
        self.rate = float(self.declare_parameter("rate", 50.0).value)           # Hz
        wn = float(self.declare_parameter("wn", 1.5).value)                     # rad/s, PD natural frequency (G1b)
        zeta = float(self.declare_parameter("zeta", 1.0).value)                 # PD damping ratio (G1b)
        tilt_max = math.radians(float(self.declare_parameter("tilt_max_deg", 20.0).value))
        if self.mode not in ("position", "attitude"):
            raise ValueError(f"mode must be 'position' or 'attitude', not {self.mode!r}")

        self.m, self.g = io.X500_MASS, io.G
        self.kp, self.kd = wn * wn, 2.0 * zeta * wn                             # per unit mass
        self.mu_xy_max = self.m * self.g * math.tan(tilt_max)                   # N, horizontal |mu| limit
        self.mu_z_max = 0.5 * self.m * self.g                                   # N, vertical |mu| limit
        self.thrust_model = io.RotorThrustModel()

        q = io.PX4_QOS
        self.pub_mode = self.create_publisher(OffboardControlMode, io.TOPIC_OFFBOARD_MODE, q)
        self.pub_traj = self.create_publisher(TrajectorySetpoint, io.TOPIC_TRAJECTORY_SP, q)
        self.pub_att = self.create_publisher(VehicleAttitudeSetpoint, io.TOPIC_ATTITUDE_SP, q)
        self.pub_cmd = self.create_publisher(VehicleCommand, io.TOPIC_VEHICLE_COMMAND, q)
        self.create_subscription(VehicleLocalPosition, io.TOPIC_LOCAL_POSITION, self._on_lpos, q)
        self.create_subscription(VehicleAttitude, io.TOPIC_ATTITUDE, self._on_att, q)
        self.create_subscription(VehicleStatus, io.TOPIC_STATUS, self._on_status, q)

        self.lpos = None
        self.euler = np.zeros(3)
        self.nav_state, self.armed = -1, False
        self.p0 = None
        self.ticks = 0
        self.t_ref = None           # node time (s) when PX4 first reports armed + offboard
        self.landing_sent = None
        self.disarmed_since = None
        self.rows = []
        self.done = False
        self.create_timer(1.0 / self.rate, self._tick)
        self.get_logger().info(f"G1 mode={self.mode}, out={self.out}, T={self.phase_s} s, "
                               f"m={self.m:.4f} kg, hover u={self.thrust_model.throttle(self.m * self.g):.4f}")

    # ---------------- subscriptions
    def _on_lpos(self, msg):
        self.lpos = msg

    def _on_att(self, msg):
        self.euler = io.quaternion_to_euler_zyx(msg.q)

    def _on_status(self, msg):
        self.nav_state, self.armed = int(msg.nav_state), int(msg.arming_state) == io.ARMING_STATE_ARMED

    # ---------------- reference
    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _reference(self, t: float):
        """Return (phase, position (3,), velocity (3,)) in NED at time t since t_ref."""
        T, up = self.phase_s, np.array([0.0, 0.0, -1.0])
        hover = self.p0 + self.alt * up
        if t < T:
            h = min(self.climb_rate * t, self.alt)
            v = self.climb_rate * up if h < self.alt else np.zeros(3)
            return 0, self.p0 + h * up, v
        if t < 2 * T:
            return 1, hover + np.array([self.step_x, 0.0, 0.0]), np.zeros(3)
        if t < 3 * T:
            return 2, hover + np.array([self.step_x, 0.0, 0.0]) + self.step_up * up, np.zeros(3)
        if t < 4 * T:
            return 3, hover, np.zeros(3)
        return 4, hover, np.zeros(3)

    # ---------------- control (G1b)
    def _attitude_command(self, p, v, p_r, v_r):
        """PD on position -> mu (N, NED), m v_dot = -mu; D30 -> (f_T, Theta_r); thrust model -> u."""
        a_d = -self.kp * (p - p_r) - self.kd * (v - v_r)            # desired acceleration, m/s^2
        mu = -self.m * a_d
        n_xy = float(np.hypot(mu[0], mu[1]))
        if n_xy > self.mu_xy_max:
            mu[:2] *= self.mu_xy_max / n_xy
        mu[2] = float(np.clip(mu[2], -self.mu_z_max, self.mu_z_max))
        f_T, theta_r = thrust_mapping(mu, self.m, self.g, 0.0)
        return mu, f_T, theta_r, self.thrust_model.throttle(f_T)

    # ---------------- main loop
    def _send(self, command, p1=0.0, p2=0.0):
        self.pub_cmd.publish(io.vehicle_command_msg(VehicleCommand, self, command, p1, p2))

    def _tick(self):
        if self.done or self.lpos is None or not (self.lpos.xy_valid and self.lpos.z_valid):
            return
        p = np.array([self.lpos.x, self.lpos.y, self.lpos.z], float)
        v = np.array([self.lpos.vx, self.lpos.vy, self.lpos.vz], float)
        if self.p0 is None:
            self.p0 = p.copy()
            self.get_logger().info(f"start point p0 = {np.round(self.p0, 3)} (NED)")
        now = self._now()
        self.ticks += 1
        in_offboard = self.armed and self.nav_state == io.NAV_STATE_OFFBOARD
        if self.t_ref is None and in_offboard:
            self.t_ref = now
            self.get_logger().info("armed and in offboard: reference starts")
        t = now - self.t_ref if self.t_ref is not None else 0.0
        phase, p_r, v_r = self._reference(t) if self.t_ref is not None else (-1, self.p0.copy(), np.zeros(3))

        # Heartbeat + setpoint every tick until landing is commanded.
        mu, f_T, theta_r, u = np.full(3, np.nan), math.nan, np.full(3, np.nan), math.nan
        if phase < 4:
            self.pub_mode.publish(io.offboard_mode_msg(OffboardControlMode, self, position=self.mode == "position",
                                                       attitude=self.mode == "attitude"))
            if self.mode == "position":
                sp = TrajectorySetpoint()
                sp.timestamp = io.timestamp_us(self)
                sp.position = [float(c) for c in p_r]
                sp.velocity = [math.nan] * 3
                sp.acceleration = [math.nan] * 3
                sp.jerk = [math.nan] * 3
                sp.yaw, sp.yawspeed = 0.0, math.nan
                self.pub_traj.publish(sp)
            else:
                mu, f_T, theta_r, u = self._attitude_command(p, v, p_r, v_r)
                att = VehicleAttitudeSetpoint()
                att.timestamp = io.timestamp_us(self)
                att.q_d = [float(c) for c in io.euler_zyx_to_quaternion(theta_r)]
                att.thrust_body = [0.0, 0.0, -float(u)]
                att.yaw_sp_move_rate = 0.0
                self.pub_att.publish(att)

        # Mode switch + arm after 0.5 s of setpoints (PX4 needs a setpoint stream first); repeat once a second.
        if self.t_ref is None and self.ticks >= int(0.5 * self.rate) and self.ticks % int(self.rate) == 0:
            self._send(io.CMD_DO_SET_MODE, 1.0, 6.0)
            self._send(io.CMD_ARM_DISARM, 1.0)
            if self.ticks > 30 * self.rate:
                self.get_logger().error("no offboard + armed after 30 s; giving up")
                self._finish()
                return

        # Landing.
        if phase == 4 and (self.landing_sent is None or (now - self.landing_sent > 1.0
                                                          and self.nav_state == io.NAV_STATE_OFFBOARD)):
            self._send(io.CMD_NAV_LAND)
            if self.landing_sent is None:
                self.get_logger().info("test done: landing")
            self.landing_sent = now
        if phase == 4 and not self.armed:
            self.disarmed_since = self.disarmed_since or now
            if now - self.disarmed_since > 1.0:
                self._finish()
                return

        # t_px4: PX4's sample time of the position used here (s); compared with t it shows whether the simulation
        # kept running when the node paused (G1 timing check).
        self.rows.append([t, self.lpos.timestamp_sample * 1e-6, phase, *p_r, *p, *v, *self.euler, theta_r[0], theta_r[1], f_T, u, *mu,
                          self.nav_state, int(self.armed)])

    def _finish(self):
        self.done = True
        Path(self.out).parent.mkdir(parents=True, exist_ok=True)
        with open(self.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(self.COLUMNS)
            w.writerows(self.rows)
        self.get_logger().info(f"wrote {len(self.rows)} rows to {self.out}")
        raise SystemExit(0)


def main(args=None):
    rclpy.init(args=args)
    node = G1Offboard()
    try:
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
