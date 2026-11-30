"""A2 leg holding, impedance, and approximate skyhook control from measurable signals."""

import json
import math
from pathlib import Path

import numpy as np

from controller import VerticalVelocityEstimator

ROOT = Path(__file__).resolve().parents[2]
PARAMS = json.loads((ROOT / "00_Shared/Robot_Parameters_V2.json").read_text(encoding="utf-8"))
WIP = PARAMS["wip"]
HIP_PEAK_NM = PARAMS["motors"][PARAMS["joint_motor"]["name"]]["model"]["ctrl_limit_Nm"]


def stroke_guard_force(stroke_m, stroke_speed_m_s):
    """Virtual end-stop force; 45 mm onset leaves 15 mm to the 60 mm limit."""
    excess = max(0.0, abs(stroke_m) - 0.045)
    if not excess:
        return 0.0
    outward_speed = max(0.0, np.sign(stroke_m) * stroke_speed_m_s)
    return -np.sign(stroke_m) * (5000.0 * excess + 200.0 * outward_speed)


class LegController:
    MODES = ("locked", "velocity_target", "impedance", "skyhook", "adaptive_skyhook")

    def __init__(self, sim, mode="locked", velocity_gain_s=0.05, roll_control=True,
                 stiffness_N_m=726.0, damping_ratio=0.7, stroke_guard=False):
        if mode not in self.MODES:
            raise ValueError(f"unknown leg mode: {mode}")
        self.sim, self.mode = sim, mode
        self.velocity_gain_s, self.roll_control = velocity_gain_s, roll_control
        self.stroke_guard = stroke_guard
        self.sprung_mass_kg = WIP["m_p"] / 2
        self.stiffness_N_m = stiffness_N_m
        self.damping_Ns_m = 2 * damping_ratio * math.sqrt(self.sprung_mass_kg * stiffness_N_m)
        self.stand_z = float(sim.poses["stand"]["O"][1])
        self.integral = np.zeros(4)
        self.estimator = VerticalVelocityEstimator()
        self.road_acc_sq = 0.0
        self.active = False
        self.activation_time_s = None

    def targets(self, obs, vertical_speed):
        q = np.asarray(obs["imu_quat"], float)
        w, x, y, z = q
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        differential = 0.04 * roll + 0.01 * float(obs["imu_gyro"][0]) if self.roll_control else 0.0
        heave = self.velocity_gain_s * vertical_speed if self.mode == "velocity_target" else 0.0
        return tuple(float(np.clip(self.stand_z + heave + side * differential,
                                   self.stand_z - 0.06, self.stand_z + 0.06)) for side in (1, -1))

    def hold_command(self, q, qd, target_q):
        error = target_q - q
        self.integral = np.clip(self.integral + error * self.sim.dt_ctrl, -0.04, 0.04)
        return 400 * error + 3000 * self.integral - 8 * qd

    def step(self, obs):
        v_z = self.estimator.update(obs)
        if self.mode == "adaptive_skyhook" and not self.active:
            t = float(obs["t"])
            if t < 0.5:
                self.road_acc_sq = 0.0  # ignore rolling-start contact transient
            else:
                alpha = min(1.0, self.sim.dt_ctrl / 0.3)
                self.road_acc_sq += alpha * (self.estimator.acc_z**2 - self.road_acc_sq)
            if t > 0.8 and self.road_acc_sq > 0.8**2:
                self.active = True  # latch: skyhook itself suppresses the trigger signal
                self.activation_time_s = float(obs["t"])
        q, qd = np.asarray(obs["joint_q"], float), np.asarray(obs["joint_qd"], float)
        if self.mode in ("locked", "velocity_target") or (self.mode == "adaptive_skyhook" and not self.active):
            if self.mode != "velocity_target":
                target_q = self.sim.pose_q("stand")
            else:
                left, right = self.targets(obs, v_z)
                target_q = np.r_[self.sim.pose_q((0.0, left))[:2], self.sim.pose_q((0.0, right))[2:]]
            return self.hold_command(q, qd, target_q)

        commands = []
        for side, target_z in enumerate(self.targets(obs, v_z)):
            pair = q[2 * side:2 * side + 2]
            rates = qd[2 * side:2 * side + 2]
            point = self.sim.fb.points(*pair)[2]
            eps = 1e-5
            jac = np.column_stack([(self.sim.fb.points(*(pair + np.eye(2)[i] * eps))[2]
                                    - self.sim.fb.points(*(pair - np.eye(2)[i] * eps))[2]) / (2 * eps)
                                   for i in range(2)])
            point_rate = jac @ rates
            fx = -1000 * point[0] - 30 * point_rate[0]
            fz = -self.sprung_mass_kg * 9.81 - self.stiffness_N_m * (point[1] - target_z)
            fz += -self.damping_Ns_m * point_rate[1] if self.mode == "impedance" else self.damping_Ns_m * v_z
            if self.stroke_guard:
                fz += stroke_guard_force(point[1] - self.stand_z, point_rate[1])
            commands.extend(jac.T @ np.array([fx, fz]))
        commands = np.asarray(commands)
        if self.mode == "adaptive_skyhook":
            blend = min(1.0, (float(obs["t"]) - self.activation_time_s) / 0.4)
            if blend < 1.0:
                commands = blend * commands + (1 - blend) * self.hold_command(q, qd, self.sim.pose_q("stand"))
        return np.clip(commands, -HIP_PEAK_NM, HIP_PEAK_NM)
