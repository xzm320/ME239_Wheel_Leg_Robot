"""Reproducible MuJoCo trials for the A2 controller; no simulation truth in feedback."""

import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
A2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "00_Shared"))
from v2sim import V2Sim  # noqa: E402
from controller import BalanceController, CascadePID, heading_differential, split_wheels  # noqa: E402
from leg_controller import LegController  # noqa: E402
from wip_study import acceleration_reference, W  # noqa: E402


def set_road(sim, seed=None, single_side=False):
    """Replace only this MuJoCo instance's height field for paired road trials."""
    if seed is None and not single_side:
        return
    model = sim.model
    nrow, ncol = int(model.hfield_nrow[0]), int(model.hfield_ncol[0])
    rx, ry, scale, _ = model.hfield_size[0]
    geom = next(i for i in range(model.ngeom) if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_HFIELD)
    center_x, _, base_z = model.geom_pos[geom]
    x, y = np.meshgrid(np.linspace(center_x - rx, center_x + rx, ncol), np.linspace(-ry, ry, nrow))
    if single_side:
        height = 0.05 * np.exp(-0.5 * ((x - 4.0) / 0.35) ** 2 - 0.5 * ((y - 0.225) / 0.12) ** 2)
    else:
        rng = np.random.default_rng(seed)
        height = np.zeros_like(x)
        for _ in range(40):
            wavelength = rng.uniform(0.4, 3.0)
            angle = rng.uniform(-math.pi / 3, math.pi / 3)
            phase = rng.uniform(0, 2 * math.pi)
            k = 2 * math.pi / wavelength
            height += rng.normal() * math.sqrt(wavelength) * np.sin(k * np.cos(angle) * x + k * np.sin(angle) * y + phase)
        height *= 0.04 / np.max(np.abs(height))
        fade = np.clip((x - 0.8) / 1.2, 0, 1)
        height *= fade * fade * (3 - 2 * fade)
    address = int(model.hfield_adr[0])
    model.hfield_data[address:address + nrow * ncol] = np.clip((height - base_z) / scale, 0, 1).ravel()
    mujoco.mj_forward(model, sim.data)


def run_case(name, terrain="flat", speed=0.0, duration=6.0, mode="locked", push_ns=0.0,
             rolling_start=False, decel_at=None, noise=False, randomize=False,
             roll_control=True, record=False, seed=0, max_acc=0.35, road_seed=None,
             single_side=False, velocity_gain_s=0.05, wheel_mode="lqr", damping_ratio=0.7,
             rough_speed_cap=None, stroke_guard=False, heading_hold=True):
    requested_speed = speed
    if terrain == "bumps" and rough_speed_cap is not None:
        if rough_speed_cap <= 0:
            raise ValueError("rough_speed_cap must be positive")
        speed = min(speed, rough_speed_cap)
        if rolling_start and speed < requested_speed:
            duration = max(duration, 18.0 / speed)  # cover the same x=-1 to x=17 m road span
    sim = V2Sim(terrain=terrain, noise=noise)
    obs = sim.reset(pose="stand", x0=-1.0 if rolling_start else 0.0,
                    theta=math.radians(2) if push_ns else 0.0, seed=seed, randomize=randomize)
    if terrain == "bumps":
        set_road(sim, seed=road_seed, single_side=single_side)
    if rolling_start:
        sim.data.qvel[0] = speed
        sim.data.qvel[sim.wheel_dadr] = speed / sim.r
        mujoco.mj_forward(sim.model, sim.data)
        obs = sim.observe()
    wheel = BalanceController(sim)
    cascade = CascadePID(sim) if wheel_mode == "pid" else None
    legs = LegController(sim, mode=mode, roll_control=roll_control, velocity_gain_s=velocity_gain_s,
                         damping_ratio=damping_ratio, stroke_guard=stroke_guard)
    x_ref = float(sim.wip_state(obs)[0])
    v_ref = speed if rolling_start else 0.0
    trace = {key: [] for key in ("time_s", "x_m", "speed_ref_m_s", "speed_m_s", "pitch_deg",
                                 "roll_deg", "accel_z_m_s2", "stroke_m", "yaw_deg", "lateral_m")}
    writer = None
    if record:
        import imageio.v2 as imageio
        video = A2 / "results" / f"A2_{name}.mp4"
        writer = imageio.get_writer(str(video), fps=10, macro_block_size=1)
        next_frame = 0.0
    for index in range(round(duration / sim.dt_ctrl)):
        t = index * sim.dt_ctrl
        if rolling_start:
            v_ref, a_ref = speed, 0.0
        elif decel_at is not None and t >= decel_at:
            a_ref = -max_acc * min(1.0, (t - decel_at) / 2.0)
            v_ref = max(0.0, v_ref + a_ref * sim.dt_ctrl)
            if v_ref == 0.0:
                a_ref = 0.0
        else:
            a_ref = max_acc * min(1.0, t / 2.0) if v_ref < speed else 0.0
            v_ref = min(speed, v_ref + a_ref * sim.dt_ctrl)
        x_ref += v_ref * sim.dt_ctrl
        s = sim.wip_state(obs)
        torque_ff, theta_ff = acceleration_reference(a_ref, W["poses"]["stand"]["d"])
        torque = (cascade.step(obs, v_ref, a_ref, sim.dt_ctrl) if cascade is not None
                  else wheel.balance_ctrl(obs, [x_ref, theta_ff, v_ref, 0.0], torque_ff=torque_ff))
        steering = heading_differential(sim, obs) if heading_hold else 0.0
        sim.data.xfrc_applied[sim.torso, 0] = push_ns / 0.1 if push_ns and 2 <= t < 2.1 else 0.0
        joints = legs.step(obs)
        obs = sim.step(joints, split_wheels(torque, steering))
        if writer is not None and obs["t"] >= next_frame:
            writer.append_data(sim.render("chase" if terrain == "bumps" else "side", 640, 360))
            next_frame += 0.1
        q = np.asarray(obs["imu_quat"])
        roll = math.atan2(2 * (q[0] * q[1] + q[2] * q[3]), 1 - 2 * (q[1] ** 2 + q[2] ** 2))
        cross = 2 * np.cross(q[1:], obs["imu_acc"])
        acc_z = (obs["imu_acc"] + q[0] * cross + np.cross(q[1:], cross))[2] - 9.81
        if index % 5 == 0:
            values = (t, s[0], v_ref, s[2], math.degrees(s[1]), math.degrees(roll), acc_z,
                      float(np.max(np.abs(sim.leg_O(obs)[:, 1] - legs.stand_z))),
                      math.degrees(sim.body_yaw(obs["imu_quat"])), float(obs["body_pos"][1]))
            for key, value in zip(trace, values):
                trace[key].append(float(value))
        if abs(s[1]) > math.radians(45) or abs(roll) > math.radians(45):
            break
    table = {key: np.asarray(values) for key, values in trace.items()}
    on_road = (table["x_m"] >= 2.0) & (table["x_m"] <= 16.0)
    if rolling_start:
        cruise = on_road
    else:
        cruise = table["time_s"] >= speed / max_acc + 2.0
        if decel_at is not None:
            cruise &= table["time_s"] < decel_at
    vibration = table["accel_z_m_s2"][on_road]
    speed_error = table["speed_m_s"][cruise] - table["speed_ref_m_s"][cruise]
    summary = dict(name=name, terrain=terrain, mode=mode, wheel_mode=wheel_mode, speed_target_m_s=speed,
                   speed_requested_m_s=requested_speed, rough_speed_cap_m_s=rough_speed_cap,
                   stroke_guard=stroke_guard,
                   skyhook_activation_time_s=legs.activation_time_s,
                   completed=bool(obs["t"] >= duration - sim.dt_ctrl - 1e-6), duration_s=float(obs["t"]),
                   distance_m=float(sim.wip_state(obs)[0]),
                   max_abs_pitch_deg=float(np.max(np.abs(table["pitch_deg"]))),
                   cruise_mean_abs_pitch_deg=float(np.mean(np.abs(table["pitch_deg"][cruise]))) if np.any(cruise) else None,
                   cruise_speed_error_rms_m_s=float(np.sqrt(np.mean(speed_error**2))) if len(speed_error) else None,
                   max_abs_roll_deg=float(np.max(np.abs(table["roll_deg"]))),
                   heading_hold=heading_hold, max_abs_yaw_deg=float(np.max(np.abs(table["yaw_deg"]))),
                   max_abs_lateral_m=float(np.max(np.abs(table["lateral_m"]))),
                   max_stroke_m=float(np.max(table["stroke_m"])),
                   road_vertical_accel_rms_m_s2=float(np.std(vibration)) if len(vibration) else None,
                   motor_stats=sim.stats(), seed=seed, noise=noise, randomize=randomize,
                   road_seed=road_seed, single_side=single_side,
                   velocity_gain_s=velocity_gain_s if mode == "velocity_target" else None,
                   damping_ratio=damping_ratio if mode in ("impedance", "skyhook", "adaptive_skyhook") else None)
    if writer is not None:
        writer.close()
        summary["video"] = video.relative_to(A2).as_posix()
    return {"summary": summary, "trace": trace}


CASES = {
    "push10": dict(push_ns=10.0, duration=6.0),
    "speed5": dict(speed=5.0, duration=50.0, decel_at=18.0),
    "speed5_pid": dict(speed=5.0, duration=40.0, decel_at=18.0, wheel_mode="pid"),
    "speed10": dict(speed=10.0, duration=35.0),
    "bumps1_locked": dict(terrain="bumps", speed=1.0, duration=14.0, rolling_start=True),
    "bumps1_target": dict(terrain="bumps", speed=1.0, duration=14.0, rolling_start=True, mode="velocity_target"),
    "bumps1_impedance": dict(terrain="bumps", speed=1.0, duration=14.0, rolling_start=True, mode="impedance"),
    "bumps1_skyhook": dict(terrain="bumps", speed=1.0, duration=14.0, rolling_start=True, mode="skyhook"),
    "bumps1_adaptive": dict(terrain="bumps", speed=1.0, duration=14.0, rolling_start=True, mode="adaptive_skyhook"),
    "bumps3_locked": dict(terrain="bumps", speed=3.0, duration=6.0, rolling_start=True),
    "bumps3_target": dict(terrain="bumps", speed=3.0, duration=6.0, rolling_start=True, mode="velocity_target"),
    "bumps3_skyhook": dict(terrain="bumps", speed=3.0, duration=6.0, rolling_start=True, mode="skyhook"),
    "bumps5_locked": dict(terrain="bumps", speed=5.0, duration=3.6, rolling_start=True),
    "bumps5_target": dict(terrain="bumps", speed=5.0, duration=3.6, rolling_start=True, mode="velocity_target"),
    "bumps5_impedance": dict(terrain="bumps", speed=5.0, duration=3.6, rolling_start=True, mode="impedance"),
    "bumps5_skyhook": dict(terrain="bumps", speed=5.0, duration=3.6, rolling_start=True, mode="skyhook"),
    "bumps10_locked": dict(terrain="bumps", speed=10.0, duration=1.8, rolling_start=True),
    "bumps10_target": dict(terrain="bumps", speed=10.0, duration=1.8, rolling_start=True, mode="velocity_target"),
    "bumps10_impedance": dict(terrain="bumps", speed=10.0, duration=1.8, rolling_start=True, mode="impedance"),
    "bumps10_skyhook": dict(terrain="bumps", speed=10.0, duration=1.8, rolling_start=True, mode="skyhook"),
    "single_side_locked": dict(terrain="bumps", speed=1.0, duration=8.0, rolling_start=True),
    "single_side_target": dict(terrain="bumps", speed=1.0, duration=8.0, rolling_start=True, mode="velocity_target"),
}


def format_result(result):
    summary = json.dumps(result["summary"], ensure_ascii=False, indent=2).replace("\n", "\n  ")
    traces = ",\n".join(f'    "{key}": {json.dumps(values, separators=(",", ":"))}'
                          for key, values in result["trace"].items())
    return '{\n  "summary": ' + summary + ',\n  "trace": {\n' + traces + '\n  }\n}\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--road-seed", type=int)
    parser.add_argument("--leg-gain", type=float, default=0.05)
    parser.add_argument("--no-roll", action="store_true")
    parser.add_argument("--damping-ratio", type=float, default=0.7)
    parser.add_argument("--rough-speed-cap", type=float)
    parser.add_argument("--stroke-guard", action="store_true")
    args = parser.parse_args()
    label = f"{args.case}_road{args.road_seed}" if args.road_seed is not None else args.case
    if args.leg_gain != 0.05:
        label += f"_gain{args.leg_gain:g}"
    if args.no_roll:
        label += "_no_roll"
    if args.damping_ratio != 0.7:
        label += f"_zeta{args.damping_ratio:g}"
    if args.rough_speed_cap is not None:
        label += f"_cap{args.rough_speed_cap:g}"
    if args.stroke_guard:
        label += "_guard"
    if args.seed:
        label += f"_seed{args.seed}"
    if args.noise:
        label += "_noise"
    if args.randomize:
        label += "_randomized"
    result = run_case(label, **CASES[args.case], record=args.record,
                      noise=args.noise, randomize=args.randomize, seed=args.seed,
                      road_seed=args.road_seed, single_side=args.case.startswith("single_side"),
                      velocity_gain_s=args.leg_gain, roll_control=not args.no_roll,
                      damping_ratio=args.damping_ratio, rough_speed_cap=args.rough_speed_cap,
                      stroke_guard=args.stroke_guard)
    path = A2 / "results" / f"A2_{label}.json"
    path.write_text(format_result(result), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
