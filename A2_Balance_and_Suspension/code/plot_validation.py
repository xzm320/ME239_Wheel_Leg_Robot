"""Generate A2 acceptance plots from the saved MuJoCo traces."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parents[1] / "results"


def trial(name):
    return json.loads((OUT / f"A2_{name}.json").read_text(encoding="utf-8"))


def speed_plot():
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex="col", layout="constrained")
    for column, speed in enumerate((5, 10)):
        trace = trial(f"speed{speed}")["trace"]
        time = np.asarray(trace["time_s"])
        axes[0, column].plot(time, trace["speed_ref_m_s"], "k--", label="Reference")
        axes[0, column].plot(time, trace["speed_m_s"], label="LQR")
        axes[0, column].set(title=f"{speed} m/s flat-ground trial", ylabel="Speed (m/s)")
        axes[1, column].plot(time, trace["pitch_deg"], label="LQR")
        if speed == 5:
            pid = trial("speed5_pid")["trace"]
            axes[0, column].plot(pid["time_s"], pid["speed_m_s"], label="Cascade PI-PD", alpha=0.8)
            axes[1, column].plot(pid["time_s"], pid["pitch_deg"], label="Cascade PI-PD", alpha=0.8)
        axes[1, column].axhline(12, color="tab:red", linestyle="--", label="12° acceleration limit")
        axes[1, column].set(xlabel="Time (s)", ylabel="Pitch (degrees)")
        for ax in axes[:, column]:
            ax.grid(alpha=0.2)
    axes[0, 0].legend()
    axes[1, 0].legend()
    fig.savefig(OUT / "A2_speed_tracking.png", dpi=160)
    plt.close(fig)


def vibration_plot():
    speeds = np.array([1, 3, 5, 10])
    locked = [trial(f"bumps{s}_locked")["summary"]["road_vertical_accel_rms_m_s2"] for s in speeds]
    target = [trial(f"bumps{s}_target")["summary"]["road_vertical_accel_rms_m_s2"] for s in speeds]
    skyhook = [trial(f"bumps{s}_skyhook")["summary"]["road_vertical_accel_rms_m_s2"] for s in (1, 3, 5, 10)]
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(speeds, locked, "o-", label="Locked legs")
    ax.plot(speeds[:3], skyhook[:3], "o-", label="IMU-based skyhook, completed")
    ax.plot(speeds[:3], target[:3], "o--", label="IMU-based leg target, completed")
    ax.plot([10, 10], [target[3], skyhook[3]], "rx", ms=11, mew=2, label="10 m/s active trials fell")
    ax.plot(speeds, np.array(locked) / 2, "k--", alpha=0.5, label="50% reduction threshold")
    ax.set(xlabel="Target speed (m/s)", ylabel="Road vertical acceleration RMS (m/s²)",
           title="MuJoCo bumps, matched wheel controller and road")
    ax.set_xticks(speeds)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.savefig(OUT / "A2_vibration_vs_speed.png", dpi=160)
    plt.close(fig)


def roll_plot():
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    for name, label in (("single_side_locked", "Locked"),
                        ("single_side_target_no_roll", "Leg target, roll control off"),
                        ("single_side_target", "Leg target, roll control on")):
        trace = trial(name)["trace"]
        ax.plot(trace["x_m"], trace["roll_deg"], label=label)
    ax.set(xlabel="Wheel-axle position (m)", ylabel="Body roll (degrees)",
           title="Left-wheel-only bump at x = 4 m")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.savefig(OUT / "A2_single_side_roll.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    speed_plot()
    vibration_plot()
    roll_plot()
    print("Saved A2_speed_tracking.png, A2_vibration_vs_speed.png, A2_single_side_roll.png")
