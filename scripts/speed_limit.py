#!/usr/bin/env python3
"""Measure sustained rough-terrain speed limits on the long shared road."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
import json
import math
import os
from pathlib import Path
import platform

if platform.system() == "Windows":
    os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco
import numpy as np

if __package__:
    from scripts.controller import (
        BalanceSpeedController,
        IndependentLegController,
        balance_gains,
        configure_leg_servos,
        heading_gains,
        heading_torque_nm,
        quaternion_pitch,
        quaternion_roll_yaw,
    )
else:
    from controller import (
        BalanceSpeedController,
        IndependentLegController,
        balance_gains,
        configure_leg_servos,
        heading_gains,
        heading_torque_nm,
        quaternion_pitch,
        quaternion_roll_yaw,
    )

ROOT = Path(__file__).resolve().parents[1]
START_X_M = 4.0
ROUGH_X_M = 10.0
FINISH_X_M = 140.0
LANE_HALF_WIDTH_M = 14.0
POSE_ACTUATORS = {
    "control": ("left_hip", "left_knee", "right_hip", "right_knee"),
    "4-bar": ("left_hip", "left_strut", "right_hip", "right_strut"),
}


@dataclass(frozen=True)
class Result:
    target_m_s: float
    stable: bool
    reason: str
    final_x_m: float
    time_s: float
    rough_mean_m_s: float
    rough_max_roll_deg: float
    rough_max_pitch_deg: float


def _actuator(model: mujoco.MjModel, name: str) -> int:
    result = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    if result < 0:
        raise ValueError(f"missing actuator: {name}")
    return result


def run(robot: str, target_m_s: float, profile: str = "rough", *,
        gains_override=None, roll_limit_deg: float = 15.0,
        pitch_limit_deg: float = 45.0, min_speed_fraction: float = 0.65,
        duration_override_s: float | None = None, model_configure=None,
        observer=None, initial_roll_rad: float = 0.0,
        failure_criterion: str = "attitude") -> Result:
    model = mujoco.MjModel.from_xml_path(
        str(ROOT / "models" / robot / "scene.xml")
    )
    configure_leg_servos(model, robot, profile)
    if model_configure is not None:
        model_configure(model)
    data = mujoco.MjData(model)
    if initial_roll_rad:
        data.qpos[3:7] = (math.cos(initial_roll_rad / 2), math.sin(initial_roll_rad / 2), 0, 0)
    mujoco.mj_forward(model, data)
    pose = {name: _actuator(model, name) for name in POSE_ACTUATORS[robot]}
    wheels = [_actuator(model, name) for name in ("left_wheel", "right_wheel")]
    balance = BalanceSpeedController(
        float(model.opt.timestep), gains_override or balance_gains(robot, profile)
    )
    legs = IndependentLegController(robot, float(model.opt.timestep))
    heading = heading_gains(robot, "rough")

    rough_speeds: list[float] = []
    max_roll = 0.0
    max_pitch = 0.0
    reason = "time limit"
    trunk_geom_id = model.geom("trunk_collision").id
    terrain_geom_id = model.geom("terrain").id
    inverted_time_s = 0.0
    duration_s = duration_override_s or min(
        180.0,
        max(25.0, 8.0 + 1.6 * (FINISH_X_M - START_X_M) / max(target_m_s, 0.5)),
    )

    for _ in range(round(duration_s / float(model.opt.timestep))):
        pitch = quaternion_pitch(data.qpos[3:7])
        roll, yaw = quaternion_roll_yaw(data.qpos[3:7])
        ramp = min(1.0, max(0.0, (float(data.time) - 0.5) / 3.0))
        output = balance.update(
            target_speed_m_s=target_m_s * ramp,
            forward_speed_m_s=float(data.qvel[0]),
            pitch_rad=pitch,
            pitch_rate_rad_s=float(data.qvel[4]),
        )
        lane = heading_torque_nm(
            heading,
            lateral_m=float(data.qpos[1]),
            lateral_speed_m_s=float(data.qvel[1]),
            yaw_rad=yaw,
            yaw_rate_rad_s=float(data.qvel[5]),
            roll_rad=roll,
            roll_rate_rad_s=float(data.qvel[3]),
        )
        leg_pose = legs.update(
            mode="rough",
            roll_rad=roll,
            roll_rate_rad_s=float(data.qvel[3]),
        )
        for name, index in pose.items():
            data.ctrl[index] = leg_pose.values[name]
        data.ctrl[wheels[0]] = np.clip(output.wheel_torque_nm + lane, -45.0, 45.0)
        data.ctrl[wheels[1]] = np.clip(output.wheel_torque_nm - lane, -45.0, 45.0)
        if observer is not None:
            observer(model, data, output, leg_pose)
        mujoco.mj_step(model, data)

        x_m = float(data.qpos[0])
        if x_m >= ROUGH_X_M:
            rough_speeds.append(float(data.qvel[0]))
            max_roll = max(max_roll, abs(roll))
            max_pitch = max(max_pitch, abs(pitch))
        if not np.isfinite(data.qpos).all():
            reason = "non-finite state"
            break
        if failure_criterion == "contact":
            if any({contact.geom1, contact.geom2} == {trunk_geom_id, terrain_geom_id}
                   for contact in data.contact):
                reason = "chassis contacted terrain"
                break
            # A brief airborne tilt may recover; sustained inversion cannot
            # be counted as a successful traversal even without contact.
            if abs(roll) >= math.radians(90) or abs(pitch) >= math.radians(90):
                inverted_time_s += float(model.opt.timestep)
            else:
                inverted_time_s = 0.0
            if inverted_time_s >= 0.5:
                reason = "sustained inversion"
                break
        elif failure_criterion == "attitude":
            if abs(roll) > math.radians(45.0):
                reason = "rollover threshold"
                break
            if abs(pitch) > math.radians(60.0):
                reason = "pitch-over threshold"
                break
            if float(data.qpos[2]) < 0.12:
                reason = "body collapsed"
                break
        else:
            raise ValueError(f"unknown failure criterion: {failure_criterion}")
        if abs(float(data.qpos[1])) > LANE_HALF_WIDTH_M:
            reason = "left road"
            break
        if x_m >= FINISH_X_M:
            reason = "finished"
            break

    rough_mean = float(np.mean(rough_speeds)) if rough_speeds else 0.0
    stable = (
        reason == "finished"
        and rough_mean >= min_speed_fraction * target_m_s
        and (failure_criterion == "contact" or max_roll <= math.radians(roll_limit_deg))
        and (failure_criterion == "contact" or max_pitch <= math.radians(pitch_limit_deg))
    )
    if reason == "finished" and not stable:
        if max_roll > math.radians(roll_limit_deg):
            reason = f"finished, roll above {roll_limit_deg:g} deg"
        elif max_pitch > math.radians(pitch_limit_deg):
            reason = f"finished, pitch above {pitch_limit_deg:g} deg"
        else:
            reason = "finished, insufficient sustained speed"
    return Result(
        target_m_s,
        stable,
        reason,
        float(data.qpos[0]),
        float(data.time),
        rough_mean,
        math.degrees(max_roll),
        math.degrees(max_pitch),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=("control", "4-bar"), required=True)
    parser.add_argument("--speeds", type=float, nargs="+", required=True)
    parser.add_argument("--profile", choices=("rough", "stand"), default="rough",
                        help="Longitudinal gains and leg servo damping; terrain and roll feedback stay rough.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--criterion", choices=("contact", "traversal", "strict"), default="contact",
                        help="Contact: chassis-ground contact or sustained inversion; traversal: legacy 45-degree attitude cutoff; strict: 15-degree cutoff")
    args = parser.parse_args()
    print("target  stable  rough_mean  roll  pitch  x  reason", flush=True)
    results = []
    for speed in args.speeds:
        if args.criterion == "contact":
            limits = dict(min_speed_fraction=0, duration_override_s=180,
                          failure_criterion="contact")
        elif args.criterion == "traversal":
            limits = dict(roll_limit_deg=45, pitch_limit_deg=60,
                          min_speed_fraction=0, duration_override_s=180,
                          failure_criterion="attitude")
        else:
            limits = {}
        result = run(args.robot, speed, args.profile, **limits)
        results.append(asdict(result))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps({"robot": args.robot, "profile": args.profile,
                "gains": asdict(balance_gains(args.robot, args.profile)),
                "criterion": args.criterion, "limits": limits,
                "start_x_m": START_X_M, "finish_x_m": FINISH_X_M,
                "results": results}, indent=2) + "\n")
        print(
            f"{result.target_m_s:5.2f}   {str(result.stable):5s}   "
            f"{result.rough_mean_m_s:8.2f}  "
            f"{result.rough_max_roll_deg:5.1f}  "
            f"{result.rough_max_pitch_deg:5.1f}  "
            f"{result.final_x_m:6.1f}  {result.reason}",
            flush=True,
        )


if __name__ == "__main__":
    main()
