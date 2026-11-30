"""Paired random-road statistics, including absolute change and roll trade-off."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results"


def summary(mode, seed):
    path = OUT / f"A2_bumps1_{mode}_road{seed}.json"
    return json.loads(path.read_text(encoding="utf-8"))["summary"]


def main():
    rows = []
    for seed in range(8):
        locked = summary("locked", seed)
        baseline = locked["road_vertical_accel_rms_m_s2"]
        for mode in ("locked", "skyhook", "adaptive"):
            run = summary(mode, seed)
            rms = run["road_vertical_accel_rms_m_s2"]
            rows.append(dict(road_seed=seed, mode=mode, completed=run["completed"],
                             vertical_rms_m_s2=rms, absolute_reduction_m_s2=baseline - rms,
                             relative_reduction_pct=100 * (1 - rms / baseline),
                             max_abs_roll_deg=run["max_abs_roll_deg"],
                             max_stroke_mm=1000 * run["max_stroke_m"],
                             skyhook_activation_time_s=run.get("skyhook_activation_time_s"),
                             passes_50pct=bool(run["completed"] and rms <= baseline / 2)))
    (OUT / "A2_random_road_comparison.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    x = np.arange(8)
    for i, mode in enumerate(("locked", "skyhook", "adaptive")):
        selected = [row for row in rows if row["mode"] == mode]
        offset = (i - 1) * 0.23
        for ax, key in zip(axes, ("vertical_rms_m_s2", "relative_reduction_pct", "max_abs_roll_deg")):
            ax.bar(x + offset, [row[key] for row in selected], 0.22, label=mode)
    for ax, title, ylabel in zip(axes,
                                  ("Absolute vibration", "Improvement over locked", "Roll trade-off"),
                                  ("RMS (m/s²)", "Reduction (%)", "Maximum |roll| (deg)")):
        ax.set(title=title, ylabel=ylabel, xlabel="Road seed", xticks=x)
        ax.grid(axis="y", alpha=0.2)
    axes[1].axhline(50, color="black", linestyle="--", linewidth=1)
    axes[0].legend(fontsize=8)
    fig.savefig(OUT / "A2_random_road_comparison.png", dpi=160)
    plt.close(fig)
    print("Saved A2_random_road_comparison.json and A2_random_road_comparison.png")


if __name__ == "__main__":
    main()
