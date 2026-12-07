"""PX4 v1.18 interface helpers for the ROS 2 nodes [Eng] (docs/gazebo_plan.md, G1).

Frames: PX4 local position is NED (x north, y east, z down) and attitude quaternions rotate FRD body -> NED.
Our model uses the same convention (inertial e3 down, A12; body z down, eq. (1)), so states and the D30 attitude
reference pass through without conversion: x_ours = north, y_ours = east, z_ours = down.

Thrust: eq. (1) is m v_dot = -f_T R e3 + m g e3; D30 gives (f_T, Theta_r) from F = mu + m g e3 = f_T R e3.
PX4 takes a normalized thrust u in [0, 1] (thrust_body = [0, 0, -u]). For the Gazebo x500 the motor plugin maps
u linearly to rotor speed, w = w_min + (w_max - w_min) u (SIM_GZ_EC_MIN/MAX = 150/1000 rad/s), and each rotor
gives k_f w^2 (motorConstant 8.54858e-6 N s^2, x500/model.sdf). PX4 passes u to the motors unchanged
(THR_MDL_FAC = 0), so the total thrust of a level vehicle is f(u) = 4 k_f (w_min + (w_max - w_min) u)^2.
RotorThrustModel inverts this. G1b checks it: no integral term, so a thrust-model error shows as an altitude offset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

# Topic names of PX4 v1.18 (checked with `ros2 topic list`, 2026-12-07; versioned messages carry a _vN suffix).
TOPIC_OFFBOARD_MODE = "/fmu/in/offboard_control_mode"
TOPIC_TRAJECTORY_SP = "/fmu/in/trajectory_setpoint"
TOPIC_ATTITUDE_SP = "/fmu/in/vehicle_attitude_setpoint_v1"
TOPIC_VEHICLE_COMMAND = "/fmu/in/vehicle_command"
TOPIC_LOCAL_POSITION = "/fmu/out/vehicle_local_position_v1"
TOPIC_ATTITUDE = "/fmu/out/vehicle_attitude"
TOPIC_STATUS = "/fmu/out/vehicle_status_v4"

# PX4's uXRCE-DDS topics are best-effort, transient-local, depth 1 (px4_ros_com examples).
PX4_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)

# MAVLink / PX4 constants used here (px4_msgs v1.18.0: VehicleCommand.msg, VehicleStatus.msg).
CMD_DO_SET_MODE = 176           # param1 = 1 (custom mode), param2 = 6 (PX4 main mode OFFBOARD)
CMD_ARM_DISARM = 400            # param1 = 1 arm, 0 disarm
CMD_NAV_LAND = 21
NAV_STATE_OFFBOARD = 14
ARMING_STATE_ARMED = 2

# Gazebo x500 (PX4 v1.18, Tools/simulation/gz/models/x500_base + x500): body 2.0 kg + 4 rotors of 0.016077 kg.
X500_MASS = 2.0 + 4 * 0.016076923076923075      # kg
G = 9.81                                         # m/s^2, as in config/paper_case_study.yaml


@dataclass(frozen=True)
class RotorThrustModel:
    """Total thrust f (N) of a level x500 as a function of PX4's normalized thrust u in [0, 1], and its inverse."""

    k_f: float = 8.54858e-06        # N s^2 per rotor (motorConstant)
    n_rotors: int = 4
    w_min: float = 150.0            # rad/s at u = 0 (SIM_GZ_EC_MIN)
    w_max: float = 1000.0           # rad/s at u = 1 (SIM_GZ_EC_MAX)

    def force(self, u: float) -> float:
        w = self.w_min + (self.w_max - self.w_min) * float(u)
        return self.n_rotors * self.k_f * w * w

    def throttle(self, f: float) -> float:
        w = math.sqrt(max(float(f), 0.0) / (self.n_rotors * self.k_f))
        return float(np.clip((w - self.w_min) / (self.w_max - self.w_min), 0.0, 1.0))


def euler_zyx_to_quaternion(theta: np.ndarray) -> list[float]:
    """ZYX Euler angles [phi, theta, psi] (rad, A13) -> quaternion [w, x, y, z], body FRD -> NED (PX4 q_d)."""
    phi, th, psi = (0.5 * float(a) for a in theta)
    cf, sf, ct, st, cp, sp = math.cos(phi), math.sin(phi), math.cos(th), math.sin(th), math.cos(psi), math.sin(psi)
    return [cf * ct * cp + sf * st * sp,
            sf * ct * cp - cf * st * sp,
            cf * st * cp + sf * ct * sp,
            cf * ct * sp - sf * st * cp]


def quaternion_to_euler_zyx(q) -> np.ndarray:
    """Quaternion [w, x, y, z] (body FRD -> NED) -> ZYX Euler angles [phi, theta, psi] (rad)."""
    w, x, y, z = (float(c) for c in q)
    phi = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    th = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    psi = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([phi, th, psi])


def timestamp_us(node) -> int:
    """Message timestamp in microseconds from the node clock (as in the px4_ros_com examples)."""
    return int(node.get_clock().now().nanoseconds / 1000)


def offboard_mode_msg(msg_cls, node, *, position: bool = False, attitude: bool = False):
    """OffboardControlMode heartbeat: PX4 needs it at > 2 Hz to enter and stay in offboard mode."""
    m = msg_cls()
    m.timestamp = timestamp_us(node)
    m.position, m.velocity, m.acceleration = bool(position), False, False
    m.attitude, m.body_rate, m.thrust_and_torque, m.direct_actuator = bool(attitude), False, False, False
    return m


def vehicle_command_msg(msg_cls, node, command: int, param1: float = 0.0, param2: float = 0.0):
    m = msg_cls()
    m.timestamp = timestamp_us(node)
    m.command = int(command)
    m.param1, m.param2 = float(param1), float(param2)
    m.target_system, m.target_component = 1, 1
    m.source_system, m.source_component = 1, 1
    m.from_external = True
    return m
