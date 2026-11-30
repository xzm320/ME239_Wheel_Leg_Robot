"""Numerically linearize the complete MuJoCo model at five held leg lengths."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are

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
        obs = sim.reset(pose=(0.0, z), seed=0)
        balance = BalanceController(sim)
        integral = np.zeros(4)
        for _ in range(round(10 / sim.dt_ctrl)):
            error = sim.pose_q((0.0, z)) - obs["joint_q"]
            integral += error * sim.dt_ctrl
            hips = 400 * error + 3000 * integral - 8 * obs["joint_qd"]
            torque = balance.balance_ctrl(obs, [0, 0, 0, 0])
            obs = sim.step(hips, [torque / 2, torque / 2])
        a, b = sim.linearize()
        q = np.eye(a.shape[0]) * 1e-4
        for index, weight in ((0, 1), (2, 1), (3, 20), (4, 100), (5, 1), (16, 1), (19, 2), (20, 1)):
            q[index, index] = weight
        r = np.eye(b.shape[1])
        p = solve_discrete_are(a, b, q, r)
        k = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
        rows.append(dict(leg_z_m=z, time_s=float(obs["t"]),
                         wip_state=sim.wip_state(obs).tolist(),
                         A=a.tolist(), B=b.tolist(), K=k.tolist(), P=p.tolist(),
                         open_spectral_radius=float(max(abs(np.linalg.eigvals(a)))),
                         closed_spectral_radius=float(max(abs(np.linalg.eigvals(a - b @ k))))))
        print(f"z={z:.4f} spectral radius {rows[-1]['open_spectral_radius']:.6f} -> {rows[-1]['closed_spectral_radius']:.6f}")
    result = dict(model="full 32-state/6-actuator MuJoCo tangent linearization",
                  method="V2Sim.linearize -> mujoco.mjd_transitionFD after a 10 s controlled settling run",
                  dt_s=float(sim.model.opt.timestep), state="[qpos tangent(16), qvel(16)]",
                  input=["hip_L_B", "hip_L_C", "hip_R_B", "hip_R_C", "wheel_L", "wheel_R"],
                  Q_diagonal=np.diag(q).tolist(), R_diagonal=np.diag(r).tolist(), nodes=rows)
    output = A2 / "results/A2_full_model_linearization.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
