"""Generate the A2 four-state discrete LQR schedule from shared parameters."""

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are

from wip_study import Q, ROOT, W, linear_model

sys.path.insert(0, str(ROOT / "00_Shared/model"))
from build_mjcf import FiveBar  # noqa: E402


def main():
    params = json.loads((ROOT / "00_Shared/Robot_Parameters_V2.json").read_text(encoding="utf-8"))
    p = params["parameters"]
    fb = FiveBar(params)
    stand_z = float(fb.points(math.radians(p["qB_stand_deg"]), math.radians(p["qC_stand_deg"]))[2][1])
    compact_z = -float(p["d_flip"])
    compact, stand = W["poses"]["compact"], W["poses"]["stand"]
    dt = float(params["sim"]["control_period"])
    rows = []
    for fraction in np.linspace(0, 1, 5):
        d = compact["d"] + fraction * (stand["d"] - compact["d"])
        inertia = compact["Ip"] + fraction * (stand["Ip"] - compact["Ip"])
        a, b = linear_model(d, inertia)
        ad = np.eye(4) + a * dt + a @ a * dt**2 / 2
        bd = (np.eye(4) * dt + a * dt**2 / 2) @ b
        riccati = solve_discrete_are(ad, bd, Q, np.array([[1.0]]))
        gain = np.linalg.solve(1 + bd.T @ riccati @ bd, bd.T @ riccati @ ad).ravel()
        rows.append(dict(leg_z_m=float(compact_z + fraction * (stand_z - compact_z)),
                         d_m=float(d), Ip_kgm2=float(inertia), K=gain.tolist(), P=riccati.tolist()))
    wheel_model = params["motors"][params["wheel_hub"].split(" (")[0]]["model"]
    output = dict(model="four-state wheel inverted pendulum, discrete; preliminary A3 handoff",
                  state=["x_m", "theta_rad", "x_dot_m_s", "theta_dot_rad_s"],
                  input="total wheel torque Nm", dt_s=dt,
                  total_wheel_continuous_Nm=2 * wheel_model["continuous_limit_Nm"],
                  Q=np.diag(Q).tolist(), R=1.0,
                  nodes=sorted(rows, key=lambda row: row["leg_z_m"]))
    path = Path(__file__).resolve().parents[1] / "gains.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
