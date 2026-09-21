#!/usr/bin/env python3
"""Run either vehicle in the interactive MuJoCo viewer."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import platform
import time

if platform.system() == "Windows":
    os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco
import mujoco.viewer
import numpy as np

if __package__:
    from scripts.controller import (
        BalanceSpeedController,
        IndependentLegController,
        balance_gains,
        configure_leg_servos,
        heading_torque_nm,
        heading_gains,
        quaternion_pitch,
        quaternion_roll_yaw,
    )
    from scripts.generate_terrain import terrain_height_m
else:
    from controller import (
        BalanceSpeedController,
        IndependentLegController,
        balance_gains,
        configure_leg_servos,
        heading_torque_nm,
        heading_gains,
        quaternion_pitch,
        quaternion_roll_yaw,
    )
    from generate_terrain import terrain_height_m

ROOT = Path(__file__).resolve().parents[1]
SCENES = {
    "control": ROOT / "models" / "control" / "scene.xml",
    "4-bar": ROOT / "models" / "4-bar" / "scene.xml",
}
POSE_ACTUATORS = {
    "control": ("left_hip", "left_knee", "right_hip", "right_knee"),
    "4-bar": ("left_hip", "left_strut", "right_hip", "right_strut"),
}
WHEEL_ACTUATORS = ("left_wheel", "right_wheel")
START_X_M = 4.0
MAX_WHEEL_TORQUE_NM = 45.0


def actuator_id(model: mujoco.MjModel, name: str) -> int:
    result = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    if result < 0:
        raise ValueError(f"missing actuator: {name}")
    return result


def reset(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_resetData(model, data)
    data.qpos[0] = START_X_M
    data.qpos[2] = float(model.body("trunk").pos[2]) + terrain_height_m(START_X_M, 0.0)
    mujoco.mj_forward(model, data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=tuple(SCENES), default="4-bar")
    parser.add_argument("--mode", choices=("stand", "rough"), default="stand")
    parser.add_argument("--profile", choices=("stand", "rough"),
                        help="Override longitudinal gains and servo damping, without changing driving mode")
    parser.add_argument(
        "--speed",
        type=float,
        default=None,
        help="target speed in m/s; defaults to 0 for stand and 4 for rough",
    )
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(SCENES[args.robot]))
    profile = args.profile or args.mode
    configure_leg_servos(model, args.robot, profile)
    data = mujoco.MjData(model)
    reset(model, data)

    pose = {name: actuator_id(model, name) for name in POSE_ACTUATORS[args.robot]}
    wheels = [actuator_id(model, name) for name in WHEEL_ACTUATORS]
    balance = BalanceSpeedController(
        float(model.opt.timestep), balance_gains(args.robot, profile)
    )
    legs = IndependentLegController(args.robot, float(model.opt.timestep))
    heading = heading_gains(args.robot, args.mode)
    initial_speed = args.speed if args.speed is not None else (0.0 if args.mode == "stand" else 4.0)
    command = {"speed": float(initial_speed), "steer": 0.0, "reset": False}

    def key_callback(keycode: int) -> None:
        # Avoid MuJoCo's built-in letter shortcuts (W toggles wireframe,
        # S toggles shadows, and R toggles reflections).
        if keycode == ord("="):
            command["speed"] = min(8.0, command["speed"] + 0.25)
        elif keycode == ord("-"):
            command["speed"] = max(-3.0, command["speed"] - 0.25)
        elif keycode == ord(","):
            command["steer"] = min(8.0, command["steer"] + 0.5)
        elif keycode == ord("."):
            command["steer"] = max(-8.0, command["steer"] - 0.5)
        elif keycode == ord("/"):
            command["steer"] = 0.0
        elif keycode == 257:  # GLFW Enter
            command["speed"] = 0.0
            command["steer"] = 0.0
        elif keycode in (259, 268):  # GLFW Backspace or Home
            command["reset"] = True
        print(f"target={command['speed']:+.2f} m/s  steer={command['steer']:+.1f} N·m")

    print(f"mode={args.mode}  profile={profile}  robot={args.robot}")
    print("=/− speed | ,/. steering trim | / center | Enter stop | Backspace/Home reset")
    timestep = float(model.opt.timestep)
    next_report_time = 0.0
    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        viewer.cam.distance = 4.2
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -24
        next_step = time.perf_counter()
        while viewer.is_running():
            if command["reset"]:
                reset(model, data)
                balance.reset()
                legs.reset()
                command["reset"] = False

            pitch = quaternion_pitch(data.qpos[3:7])
            roll, yaw = quaternion_roll_yaw(data.qpos[3:7])
            if args.mode == "stand":
                # Position-hold outer loop prevents a balanced vehicle from
                # slowly rolling away while its pitch remains near zero.
                requested_speed = float(
                    np.clip(0.8 * (START_X_M - float(data.qpos[0])), -1.0, 1.0)
                )
            else:
                ramp = min(1.0, max(0.0, (float(data.time) - 0.5) / 3.0))
                requested_speed = command["speed"] * ramp
            output = balance.update(
                target_speed_m_s=requested_speed,
                forward_speed_m_s=float(data.qvel[0]),
                pitch_rad=pitch,
                pitch_rate_rad_s=float(data.qvel[4]),
            )
            lane_torque = heading_torque_nm(
                heading,
                lateral_m=float(data.qpos[1]),
                lateral_speed_m_s=float(data.qvel[1]),
                yaw_rad=yaw,
                yaw_rate_rad_s=float(data.qvel[5]),
                roll_rad=roll,
                roll_rate_rad_s=float(data.qvel[3]),
            )
            leg_pose = legs.update(
                mode=args.mode,
                roll_rad=roll,
                roll_rate_rad_s=float(data.qvel[3]),
            )
            for name, index in pose.items():
                data.ctrl[index] = leg_pose.values[name]
            differential = lane_torque + command["steer"]
            data.ctrl[wheels[0]] = np.clip(
                output.wheel_torque_nm + differential,
                -MAX_WHEEL_TORQUE_NM,
                MAX_WHEEL_TORQUE_NM,
            )
            data.ctrl[wheels[1]] = np.clip(
                output.wheel_torque_nm - differential,
                -MAX_WHEEL_TORQUE_NM,
                MAX_WHEEL_TORQUE_NM,
            )
            mujoco.mj_step(model, data)

            if float(data.time) >= next_report_time:
                print(
                    f"\rv={float(data.qvel[0]):+5.2f} m/s  "
                    f"target={requested_speed:+5.2f}  "
                    f"roll={math.degrees(roll):+5.1f}°  "
                    f"leg diff={leg_pose.roll_height_correction_m * 1000:+5.1f} mm",
                    end="",
                    flush=True,
                )
                next_report_time += 0.5

            viewer.cam.lookat[:] = (float(data.qpos[0]) + 0.5, float(data.qpos[1]), 0.15)
            viewer.sync()
            next_step += timestep
            delay = next_step - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -0.1:
                next_step = time.perf_counter()
    print()


if __name__ == "__main__":
    main()
