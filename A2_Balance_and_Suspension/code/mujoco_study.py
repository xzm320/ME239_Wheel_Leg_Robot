"""A2 MuJoCo baselines and a vertical-velocity leg-target experiment."""

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "00_Shared"))
from v2sim import V2Sim  # noqa: E402
from wip_study import Q, W, linear_model  # noqa: E402

A2 = Path(__file__).resolve().parents[1]
STAND = W["poses"]["stand"]
A, B = linear_model(STAND["d"], STAND["Ip"])
DT = 0.002
AD = np.eye(4) + A * DT + A @ A * DT**2 / 2
BD = (np.eye(4) * DT + A * DT**2 / 2) @ B
P = solve_discrete_are(AD, BD, Q, np.array([[1.0]]))
K = np.linalg.solve(1 + BD.T @ P @ BD, BD.T @ P @ AD).ravel()


def hold_legs(sim, obs, state, target="stand"):
    # Refresh joint feedback at the same point in every comparison run.
    current = sim.observe()
    error = sim.pose_q(target) - current["joint_q"]
    state["integral"] = state.get("integral", np.zeros(4)) + error * sim.dt_ctrl
    return 400 * error + 3000 * state["integral"] - 8 * current["joint_qd"]


def flat_push():
    sim = V2Sim(terrain="flat")
    obs = sim.reset(pose="stand", theta=math.radians(2), seed=0)
    state, pitch = {}, []
    for step in range(round(6 / sim.dt_ctrl)):
        sim.data.xfrc_applied[sim.torso, 0] = 30.0 if 2 <= step * sim.dt_ctrl < 2.1 else 0.0
        s = sim.wip_state(obs)
        torque = float(-K @ s)
        obs = sim.step(hold_legs(sim, obs, state), [torque / 2, torque / 2])
        pitch.append(abs(s[1]))
    return dict(max_pitch_after_push_deg=math.degrees(max(pitch[round(2 / sim.dt_ctrl):])),
                final_pitch_deg=math.degrees(abs(sim.wip_state(obs)[1])),
                motor_stats=sim.stats())


def bumps(velocity_target_seconds=0.0):
    """Use simulation-only world vertical velocity to adjust leg position."""
    sim = V2Sim(terrain="bumps")
    obs = sim.reset(pose="stand", seed=0)
    state, x_ref, pitch, accel, stroke, speed_error = {}, 0.0, [], [], [], []
    stand_z = float(sim.leg_O(obs)[0, 1])
    for step in range(round(14 / sim.dt_ctrl)):
        t = step * sim.dt_ctrl
        speed_ref = min(1.0, 0.25 * t)
        x_ref += speed_ref * sim.dt_ctrl
        s = sim.wip_state(obs)
        torque = float(-K @ (s - [x_ref, 0.0, speed_ref, 0.0]))
        yaw = sim.body_yaw(obs["imu_quat"])
        steering = -(10.0 * yaw + 3.0 * obs["imu_gyro"][2])
        target = "stand"
        if velocity_target_seconds:
            z = np.clip(stand_z + velocity_target_seconds * obs["body_vel"][2], stand_z - 0.06, stand_z + 0.06)
            target = (0.0, float(z))
        joints = hold_legs(sim, obs, state, target)
        obs = sim.step(joints, [torque / 2 - steering / 2, torque / 2 + steering / 2])
        pitch.append(abs(s[1]))
        speed_error.append(s[2] - speed_ref)
        accel.append(obs["imu_acc"][2])
        stroke.append(abs(sim.leg_O(obs)[:, 1] - stand_z).max())
        if abs(s[1]) > math.radians(45):
            break
    settle = round(3 / sim.dt_ctrl)
    cruise = round(5 / sim.dt_ctrl)
    return dict(velocity_target_seconds=velocity_target_seconds, duration_s=float(obs["t"]), distance_m=float(sim.wip_state(obs)[0]),
                max_pitch_deg=math.degrees(max(pitch)), max_stroke_m=float(max(stroke)),
                cruise_speed_error_rms_m_s=float(np.sqrt(np.mean(np.square(speed_error[cruise:])))) if len(speed_error) > cruise else None,
                cruise_mean_abs_pitch_deg=math.degrees(float(np.mean(pitch[cruise:]))) if len(pitch) > cruise else None,
                vertical_accel_rms_m_s2=float(np.std(accel[settle:])) if len(accel) > settle else None,
                motor_stats=sim.stats())


def main():
    output = {"flat_push": flat_push(), "bumps_locked": bumps(),
              "bumps_velocity_target": {str(gain): bumps(gain) for gain in (0.01, 0.02, 0.05)}}
    path = A2 / "results/A2_mujoco_study.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)
    for name, result in output.items():
        if name == "bumps_velocity_target":
            for gain, item in result.items():
                print(name, gain, item["vertical_accel_rms_m_s2"], item["max_pitch_deg"], item["max_stroke_m"])
        else:
            print(name, result.get("vertical_accel_rms_m_s2"), result.get("max_pitch_deg"), result.get("max_pitch_after_push_deg"))


if __name__ == "__main__":
    main()
