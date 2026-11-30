"""Small-signal quarter-car operating map; this is a bound, not a stability proof."""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1] / "results"
sys.path.insert(0, str(ROOT / "00_Shared/model"))
from build_mjcf import FiveBar, pose_table  # noqa: E402

P = json.loads((ROOT / "00_Shared/Robot_Parameters_V2.json").read_text(encoding="utf-8"))
R = P["parameters"]["wheel_radius"]
MS, MU = P["wip"]["m_p"] / 2, P["wip"]["m_w"] / 2
KS = 726.0
CA = 2 * 0.7 * math.sqrt(MS * KS)
ROAD_AMPLITUDE = 0.04  # m, harmonic probe; not the maximum of the random road


def motor_available(model, omega):
    envelope = model["speed_envelope"]
    return max(0.0, min(model["ctrl_limit_Nm"], envelope["tau_stall_equiv_Nm"]
                         * (1 - abs(omega) / envelope["noload_rad_s"])))


def response(speed, wavelength, tire_stiffness=19000.0):
    """Return complex body/wheel height per unit sinusoidal road height."""
    omega = 2 * math.pi * speed / wavelength
    z = 1j * omega
    ct = 2 * math.sqrt(tire_stiffness * (MS + MU))  # explicit tire damping proxy
    a = KS - MS * omega**2 + z * CA
    b = -KS
    c = -KS - z * CA
    d = KS + tire_stiffness - MU * omega**2 + z * ct
    forcing = tire_stiffness + z * ct
    determinant = a * d - b * c
    return -b * forcing / determinant, a * forcing / determinant


def stand_jacobian():
    fb = FiveBar(P)
    pose = pose_table(P, fb)["stand"]
    q = np.array([pose["qB"], pose["qC"]])
    eps = 1e-5
    return np.column_stack([(fb.points(*(q + np.eye(2)[i] * eps))[2]
                             - fb.points(*(q - np.eye(2)[i] * eps))[2]) / (2 * eps)
                            for i in range(2)])


def point(speed, wavelength, tire_stiffness, jac, hip_model):
    body, wheel = response(speed, wavelength, tire_stiffness)
    omega = 2 * math.pi * speed / wavelength
    relative = body - wheel
    stroke = ROAD_AMPLITUDE * abs(relative)
    body_acc = ROAD_AMPLITUDE * omega**2 * abs(body)
    force = ROAD_AMPLITUDE * abs(KS * relative + 1j * omega * CA * body)
    gravity_torque = abs(jac[1] * MS * 9.81)
    hip_peak_bound = gravity_torque + abs(jac[1]) * force
    joint_speed = omega * stroke * abs(np.linalg.solve(jac, [0.0, 1.0]))
    hip_available = np.array([motor_available(hip_model, w) for w in joint_speed])
    return dict(stroke_m=stroke, body_accel_amplitude_m_s2=body_acc,
                hip_peak_bound_Nm=float(hip_peak_bound.max()),
                hip_available_min_Nm=float(hip_available.min()),
                hip_speed_max_rad_s=float(joint_speed.max()),
                stroke_ok=bool(stroke <= 0.06),
                hip_peak_ok=bool(np.all(hip_peak_bound <= hip_available)))


def main():
    hip = P["motors"][P["joint_motor"]["name"]]["model"]
    wheel = P["motors"][P["wheel_hub"].split(" (")[0]]["model"]
    jac = stand_jacobian()
    speeds = [1, 3, 5, 7, 10]
    wavelengths = np.linspace(0.4, 3.0, 53)
    rows = []
    for tire_stiffness in (10000.0, 19000.0, 30000.0):
        for speed in speeds:
            for wavelength in wavelengths:
                row = point(speed, wavelength, tire_stiffness, jac, hip)
                rows.append(dict(tire_stiffness_N_m=tire_stiffness, speed_m_s=speed,
                                 wavelength_m=round(float(wavelength), 3), **row))
    wheel_limits = {str(v): motor_available(wheel, v / R) for v in speeds}
    mass = P["wip"]["m_w"] + P["wip"]["I_w"] / R**2 + P["wip"]["m_p"]
    data = dict(assumptions=dict(road_amplitude_m=ROAD_AMPLITUDE, ks_N_m=KS,
                                 skyhook_damping_Ns_m=CA, tire_stiffness_proxy_N_m=[10000, 19000, 30000],
                                 tire_damping_formula="2*sqrt(kt*(ms+mu))",
                                 model="linear quarter-car, stand-pose Jacobian; excludes pitch, impact, tire lift and joint inertia"),
                wheel_motoring_limit_Nm_per_wheel=wheel_limits,
                wheel_accel_feedforward_Nm_per_wheel_at_0p35_m_s2=R * mass * 0.35 / 2,
                deceleration_distance_10_to_5_m_at_0p35_m_s2=(10**2 - 5**2) / (2 * 0.35),
                grid_csv="A2_feasibility_grid.csv")
    OUT.mkdir(exist_ok=True)
    (OUT / "A2_feasibility.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    with (OUT / data["grid_csv"]).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nominal = [r for r in rows if r["tire_stiffness_N_m"] == 19000]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), layout="constrained")
    fields = [("stroke_m", 1000, "Stroke amplitude (mm)", 60),
              ("body_accel_amplitude_m_s2", 1, "Body acceleration amplitude (m/s²)", None),
              ("hip_peak_bound_Nm", 1, "Hip peak bound (Nm)", 18)]
    for ax, (key, scale, title, threshold) in zip(axes[:3], fields):
        grid = np.array([r[key] * scale for r in nominal]).reshape(len(speeds), len(wavelengths))
        image = ax.pcolormesh(wavelengths, speeds, grid, shading="nearest")
        if threshold is not None and grid.min() < threshold < grid.max():
            ax.contour(wavelengths, speeds, grid, levels=[threshold], colors="white", linewidths=1)
        ax.set(xlabel="Road wavelength (m)", ylabel="Speed (m/s)", title=title)
        fig.colorbar(image, ax=ax)
    axis = axes[3]
    trial_speeds = np.linspace(0, 16, 161)
    axis.plot(trial_speeds, [motor_available(wheel, v / R) for v in trial_speeds], label="Motoring peak")
    axis.axhline(wheel["continuous_limit_Nm"], color="gray", linestyle="--", label="Continuous")
    axis.scatter(speeds, [wheel_limits[str(v)] for v in speeds], color="black", s=16)
    axis.set(xlabel="Forward speed (m/s)", ylabel="Per-wheel torque (Nm)",
             title="Wheel torque-speed envelope", xlim=(0, 16), ylim=(0, 24))
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)
    fig.savefig(OUT / "A2_feasibility.png", dpi=160)
    plt.close(fig)
    print("Saved A2_feasibility.json and A2_feasibility.png")


if __name__ == "__main__":
    main()
