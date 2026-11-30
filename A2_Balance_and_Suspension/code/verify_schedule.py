"""Check A3-facing gain interpolation at all five leg heights in MuJoCo."""

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
A2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "00_Shared"))
from v2sim import V2Sim  # noqa: E402
from controller import BalanceController  # noqa: E402


def main():
    nodes = json.loads((A2 / "gains.json").read_text(encoding="utf-8"))["nodes"]
    rows = []
    for node in nodes:
        z = node["leg_z_m"]
        sim = V2Sim(terrain="flat")
        obs = sim.reset(pose=(0.0, z), theta=math.radians(2), seed=0)
        balance = BalanceController(sim)
        target_q = sim.pose_q((0.0, z))
        integral = np.zeros(4)
        pitch = []
        for step in range(round(6 / sim.dt_ctrl)):
            sim.data.xfrc_applied[sim.torso, 0] = 30.0 if 2 <= step * sim.dt_ctrl < 2.1 else 0.0
            error = target_q - obs["joint_q"]
            integral += error * sim.dt_ctrl
            hips = 400 * error + 3000 * integral - 8 * obs["joint_qd"]
            torque = balance.balance_ctrl(obs, [0, 0, 0, 0])
            obs = sim.step(hips, [torque / 2, torque / 2])
            angle = abs(sim.wip_state(obs)[1])
            pitch.append(angle)
            if angle > math.radians(45):
                break
        rows.append(dict(leg_z_m=z, completed=bool(obs["t"] >= 6 - sim.dt_ctrl - 1e-6),
                         max_pitch_deg=math.degrees(max(pitch)),
                         final_pitch_deg=math.degrees(pitch[-1]), motor_stats=sim.stats()))
        print(f"z={z:.4f} completed={rows[-1]['completed']} peak={rows[-1]['max_pitch_deg']:.2f} deg")
    output = A2 / "results/A2_gain_schedule_push.json"
    output.write_text(json.dumps(dict(push_Ns=3.0, duration_s=6.0, nodes=rows), indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
