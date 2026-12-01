"""A2 wheel balance interface and an IMU-only vertical velocity estimate."""

import json
import math
from pathlib import Path

import numpy as np


GAIN_PATH = Path(__file__).resolve().parents[1] / "gains.json"


class BalanceController:
    """Bind to V2Sim (or the same observation adapter) for A3's balance_ctrl call."""

    def __init__(self, sim, gain_path=GAIN_PATH):
        self.sim = sim
        data = json.loads(Path(gain_path).read_text(encoding="utf-8"))
        self.nodes = data["nodes"]
        self.torque_limit = data["total_wheel_continuous_Nm"]

    def gain_at(self, leg_z_m):
        z = float(np.clip(leg_z_m, self.nodes[0]["leg_z_m"], self.nodes[-1]["leg_z_m"]))
        right = int(np.searchsorted([node["leg_z_m"] for node in self.nodes], z, side="right"))
        left = min(max(right - 1, 0), len(self.nodes) - 1)
        right = min(right, len(self.nodes) - 1)
        a, b = self.nodes[left], self.nodes[right]
        fraction = 0.0 if left == right else (z - a["leg_z_m"]) / (b["leg_z_m"] - a["leg_z_m"])
        return tuple((1 - fraction) * np.asarray(a[key]) + fraction * np.asarray(b[key]) for key in ("K", "P"))

    def balance_ctrl(self, obs, s_ref, leg_pose=None, torque_ff=0.0):
        """Return total wheel torque; leg_pose is None, 'stand', 'compact', or (x,z)."""
        if leg_pose is None:
            z = float(np.mean(self.sim.leg_O(obs)[:, 1]))
        elif isinstance(leg_pose, str):
            z = self.nodes[0 if leg_pose == "stand" else -1]["leg_z_m"] if leg_pose in ("stand", "compact") else None
            if z is None:
                raise ValueError(f"unsupported leg_pose: {leg_pose}")
        else:
            z = float(np.asarray(leg_pose)[1])
        gain, _ = self.gain_at(z)
        state = np.asarray(self.sim.wip_state(obs), float)
        reference = np.asarray(s_ref, float)
        if state.shape != (4,) or reference.shape != (4,):
            raise ValueError("WIP state and reference must have four elements")
        return float(np.clip(torque_ff - gain @ (state - reference), -self.torque_limit, self.torque_limit))


def heading_differential(sim, obs, yaw_ref=0.0, k_yaw=10.0, k_rate=3.0, limit=6.0):
    """Straight-line (heading) hold: differential wheel torque, tau_R - tau_L.

    Uses the IMU only: yaw from the torso's y axis (valid upright or inverted) and the
    world-vertical component of the body rate. tau_R > tau_L turns left (yaw increases).
    """
    yaw = sim.body_yaw(obs["imu_quat"])
    error = (yaw - yaw_ref + math.pi) % (2 * math.pi) - math.pi
    q = np.asarray(obs["imu_quat"], float) / np.linalg.norm(obs["imu_quat"])
    w, x, y, z = q
    world_z_row = np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])
    yaw_rate = float(world_z_row @ np.asarray(obs["imu_gyro"], float))
    return float(np.clip(-(k_yaw * error + k_rate * yaw_rate), -limit, limit))


def split_wheels(total, differential):
    """Total wheel torque and heading differential -> [tau_L, tau_R]."""
    return [total / 2 - differential / 2, total / 2 + differential / 2]


class CascadePID:
    """Speed PI to pitch reference, with pitch PD and acceleration feedforward."""

    def __init__(self, sim, gain_path=GAIN_PATH):
        self.sim = sim
        self.balance = BalanceController(sim, gain_path)
        self.integral = 0.0

    def step(self, obs, speed_ref, acceleration_ref, dt):
        from wip_study import W, acceleration_reference

        state = self.sim.wip_state(obs)
        gain, _ = self.balance.gain_at(float(np.mean(self.sim.leg_O(obs)[:, 1])))
        torque_ff, angle_ff = acceleration_reference(acceleration_ref, W["poses"]["stand"]["d"])
        error = speed_ref - state[2]
        raw = angle_ff + 0.20 * error + 0.01 * self.integral
        angle_ref = float(np.clip(raw, -math.radians(12), math.radians(12)))
        if raw == angle_ref or (raw > angle_ref and error < 0) or (raw < angle_ref and error > 0):
            self.integral = float(np.clip(self.integral + error * dt, -10.0, 10.0))
        torque = torque_ff - gain[1] * (state[1] - angle_ref) - gain[3] * state[3]
        return float(np.clip(torque, -self.balance.torque_limit, self.balance.torque_limit))


class VerticalVelocityEstimator:
    """Leaky integration of world-vertical IMU acceleration; removes low-frequency drift."""

    def __init__(self, time_constant_s=0.5):
        self.time_constant_s = time_constant_s
        self.t_prev = None
        self.v_z = 0.0
        self.acc_z = 0.0

    def update(self, obs):
        t = float(obs["t"])
        dt = 0.0 if self.t_prev is None else max(0.0, t - self.t_prev)
        self.t_prev = t
        q = np.asarray(obs["imu_quat"], float)
        q /= np.linalg.norm(q)
        acc = np.asarray(obs["imu_acc"], float)
        cross = 2 * np.cross(q[1:], acc)
        world_acc_z = (acc + q[0] * cross + np.cross(q[1:], cross))[2] - 9.81
        self.acc_z = float(world_acc_z)
        self.v_z = math.exp(-dt / self.time_constant_s) * (self.v_z + dt * world_acc_z)
        return self.v_z
