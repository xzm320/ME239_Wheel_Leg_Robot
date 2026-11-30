"""Reproduce A2's preliminary wheel-pendulum and quarter-car calculations."""

import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import solve_continuous_are


ROOT = Path(__file__).resolve().parents[2]
A2 = Path(__file__).resolve().parents[1]
W = json.loads((ROOT / "00_Shared/Robot_Parameters_V2.json").read_text(encoding="utf-8"))["wip"]
G = 9.81
Q = np.diag([1.0, 100.0, 1.0, 1.0])


def linear_model(d, inertia):
    r, mp, mw, iw = (W[k] for k in ("r", "m_p", "m_w", "I_w"))
    mass = mw + iw / r**2 + mp
    matrix = np.array([[mass, mp * d], [mp * d, inertia + mp * d**2]])
    inverse = np.linalg.inv(matrix)
    a = np.zeros((4, 4))
    a[0, 2] = a[1, 3] = 1.0
    a[2:, 1] = inverse @ [0.0, mp * G * d]
    b = np.zeros((4, 1))
    b[2:, 0] = inverse @ [1.0 / r, -1.0]
    return a, b


def lqr(d, inertia):
    a, b = linear_model(d, inertia)
    p = solve_continuous_are(a, b, Q, np.array([[1.0]]))
    k = (b.T @ p).ravel()
    return k, p, float(np.max(np.linalg.eigvals(a - b @ k[None, :]).real))


def acceleration_reference(acceleration, d):
    r, mp, mw, iw = (W[k] for k in ("r", "m_p", "m_w", "I_w"))
    torque = r * (mw + iw / r**2 + mp) * acceleration
    c = acceleration / G
    angle = math.atan(c) + math.asin(torque / (mp * G * d * math.sqrt(1 + c * c)))
    return torque, angle


def tracking_run(method, k):
    """Eight-second nonlinear WIP run, including a 3 N s push at t=2 s."""
    r, mp, mw, iw = (W[x] for x in ("r", "m_p", "m_w", "I_w"))
    d, inertia = (W["poses"]["stand"][x] for x in ("d", "Ip"))
    mass = mw + iw / r**2 + mp
    rotational = inertia + mp * d**2
    dt = 0.002
    state = np.zeros(4)
    x_ref = integral = 0.0
    rows = []
    for step in range(round(8 / dt)):
        t = step * dt
        speed_ref = min(0.5 * t, 1.5)
        acceleration = 0.5 if t < 3 else 0.0
        x_ref += speed_ref * dt
        torque_ff, theta_ff = acceleration_reference(acceleration, d)
        if method == "lqr":
            torque = torque_ff - k @ (state - [x_ref, theta_ff, speed_ref, 0.0])
        else:
            speed_error = speed_ref - state[2]
            raw = theta_ff + 0.20 * speed_error + 0.01 * integral
            theta_ref = float(np.clip(raw, -math.radians(12), math.radians(12)))
            if raw == theta_ref or (raw > theta_ref and speed_error < 0) or (raw < theta_ref and speed_error > 0):
                integral += speed_error * dt
            torque = torque_ff - k[1] * (state[1] - theta_ref) - k[3] * state[3]
        torque = float(np.clip(torque, -18.0, 18.0))
        push = 30.0 if 2.0 <= t < 2.1 else 0.0

        def derivative(y):
            _, theta, speed, omega = y
            m = np.array([[mass, mp * d * math.cos(theta)],
                          [mp * d * math.cos(theta), rotational]])
            rhs = [torque / r + mp * d * math.sin(theta) * omega**2 + push,
                   mp * G * d * math.sin(theta) - torque + push * d * math.cos(theta)]
            xdd, theta_dd = np.linalg.solve(m, rhs)
            return np.array([speed, omega, xdd, theta_dd])

        a = derivative(state)
        b = derivative(state + dt * a / 2)
        c = derivative(state + dt * b / 2)
        e = derivative(state + dt * c)
        state += dt * (a + 2 * b + 2 * c + e) / 6
        rows.append([t, speed_ref, state[1], state[2], torque])
    data = np.asarray(rows)
    error = data[:, 3] - data[:, 1]
    rms = lambda values: float(np.sqrt(np.mean(values**2)))
    return dict(speed_rms_3_to_8=rms(error[data[:, 0] >= 3]),
                speed_rms_7_to_8=rms(error[data[:, 0] >= 7]),
                peak_pitch_deg=float(np.rad2deg(np.max(np.abs(data[:, 2])))),
                peak_total_wheel_torque_Nm=float(np.max(np.abs(data[:, 4]))),
                final_speed_error_m_s=float(abs(error[-1])))


def quarter_car():
    ms, mu, ks, kt = W["m_p"] / 2, W["m_w"] / 2, 726.0, 19000.0
    ct = 2 * math.sqrt(kt * (ms + mu))
    cp, ca = [2 * damping * math.sqrt(ms * ks) for damping in (0.25, 0.7)]
    frequency = np.linspace(5, 20, 6001)
    omega = 2 * np.pi * frequency
    z = 1j * omega
    road_force = kt + z * ct

    def response(mode):
        if mode == "locked":
            return road_force / (road_force - (ms + mu) * omega**2)
        if mode == "skyhook":
            a = ks - ms * omega**2 + z * ca
            b = -ks
            c = -ks - z * ca
            d = ks + kt - mu * omega**2 + z * ct
        else:
            damper = cp if mode == "passive" else ca
            a = ks - ms * omega**2 + z * damper
            b = c = -ks - z * damper
            d = ks + kt - mu * omega**2 + z * (ct + damper)
        return -b * road_force / (a * d - b * c)

    denominator = np.trapezoid(omega**4, frequency)
    gain = lambda mode: float(np.sqrt(np.trapezoid(omega**4 * abs(response(mode))**2, frequency) / denominator))
    gains = {mode: gain(mode) for mode in ("locked", "passive", "impedance", "skyhook")}
    return dict(parameters=dict(ms_kg=ms, mu_kg=mu, ks_N_m=ks, kt_N_m=kt,
                                ct_Ns_m=ct, c_passive_Ns_m=cp, c_active_Ns_m=ca),
                band_5_to_20_Hz_acceleration_gain=gains)


def main():
    compact, stand = (W["poses"][name] for name in ("compact", "stand"))
    rows = []
    for d in np.linspace(compact["d"], stand["d"], 5):
        inertia = float(np.interp(d, [compact["d"], stand["d"]], [compact["Ip"], stand["Ip"]]))
        k, p, pole = lqr(d, inertia)
        rows.append(dict(d_m=float(d), Ip_kgm2=inertia, K=k.tolist(), P=p.tolist(), slow_pole_real_s_inv=pole))
    a, b = linear_model(stand["d"], stand["Ip"])
    output = dict(stand_linearization=dict(A=a.tolist(), B=b.ravel().tolist(),
                                           positive_open_loop_pole_s_inv=float(np.max(np.linalg.eigvals(a).real))),
                  gain_schedule=rows,
                  tracking={method: tracking_run(method, np.asarray(rows[-1]["K"])) for method in ("lqr", "pid")},
                  suspension=quarter_car())
    destination = A2 / "results/A2_wip_study.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(destination)
    print(json.dumps({"tracking": output["tracking"], "suspension": output["suspension"]}, indent=2))


if __name__ == "__main__":
    main()
