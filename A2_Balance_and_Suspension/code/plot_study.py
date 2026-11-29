"""Plot the preliminary, single-speed A2 MuJoCo comparison."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


A2 = Path(__file__).resolve().parents[1]
data = json.loads((A2 / "results/A2_mujoco_study.json").read_text(encoding="utf-8"))
names = ["Locked", "0.01 s", "0.02 s", "0.05 s"]
runs = [data["bumps_locked"], *(data["bumps_velocity_target"][gain] for gain in ("0.01", "0.02", "0.05"))]

fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
for ax, key, ylabel in (
    (axes[0], "vertical_accel_rms_m_s2", "Vertical acceleration RMS (m/s²)"),
    (axes[1], "cruise_speed_error_rms_m_s", "Cruise speed error RMS (m/s)"),
):
    values = [run[key] for run in runs]
    bars = ax.bar(names, values, color=["#777777", "#4a90b6", "#4a90b6", "#247a72"])
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(values) * 1.2)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
fig.suptitle("A2 MuJoCo, 1 m/s bumps, seed 0")
output = A2 / "results/A2_mujoco_comparison.png"
fig.savefig(output, dpi=160)
print(output)
