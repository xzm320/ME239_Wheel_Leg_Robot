"""Motor review: torque and speed demand of every task, taken from the full-model simulation records.

Reads the committed results of A2 (driving, rough road, push), A3 (lowering, hanging drive,
swing-up, full cycle) and A4 (stairs) and, if present, Integration/results. No simulation is run.
Output: A1_Design_and_Model/results/A1_motor_review.csv and A1_motor_review.md
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1] / 'results'
P = json.loads((ROOT / '00_Shared' / 'Robot_Parameters_V2.json').read_text(encoding='utf-8'))
HIP = P['motors'][P['joint_motor']['name']]
WHEEL = P['motors'][P['wheel_hub'].split(' (')[0]]
R = P['parameters']['wheel_radius']


def envelope(model, omega):
    env = model['model']['speed_envelope']
    return min(model['model']['ctrl_limit_Nm'], env['tau_stall_equiv_Nm'] * max(0.0, 1 - abs(omega) / env['noload_rad_s']))


def row(task, source, hip_peak, hip_rms, wheel_peak, wheel_rms, wheel_speed_m_s):
    omega = wheel_speed_m_s / R
    return dict(task=task, source=source,
                hip_peak_Nm=round(hip_peak, 2), hip_rms_Nm=round(hip_rms, 2),
                wheel_peak_Nm=round(wheel_peak, 2), wheel_rms_Nm=round(wheel_rms, 2),
                wheel_rpm=round(omega * 60 / (2 * math.pi)), wheel_envelope_Nm_at_speed=round(envelope(WHEEL, omega), 2),
                hip_peak_ok=hip_peak <= HIP['peak'] + 1e-9, hip_rms_ok=hip_rms <= HIP['rated'] + 1e-9,
                wheel_peak_ok=wheel_peak <= envelope(WHEEL, omega) + 1e-9, wheel_rms_ok=wheel_rms <= WHEEL['rated'] + 1e-9)


def from_a2(case, task, speed):
    s = json.loads((ROOT / 'A2_Balance_and_Suspension' / 'results' / f'A2_{case}.json').read_text(encoding='utf-8'))['summary']
    m = s['motor_stats']
    hips = [m[k] for k in m if k.startswith('hip')]
    wheels = [m[k] for k in m if k.startswith('wheel')]
    return row(task, f'A2 {case}', max(h['peak'] for h in hips), max(h['rms'] for h in hips),
               max(w['peak'] for w in wheels), max(w['rms'] for w in wheels), speed)


def from_trace(path, task, source, cols_hip, cols_wheel, speed_col=None):
    with open(path, encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    hip = np.array([[float(r[c]) for c in cols_hip] for r in rows])
    wheel = np.array([[float(r[c]) for c in cols_wheel] for r in rows])
    speed = max(abs(float(r[speed_col])) for r in rows) if speed_col else 0.0
    return row(task, source, np.abs(hip).max(), np.sqrt((hip ** 2).mean(axis=0)).max(),
               np.abs(wheel).max(), np.sqrt((wheel ** 2).mean(axis=0)).max(), speed)


def from_a4(terrain):
    m = np.load(ROOT / 'A4_Stair_Climbing' / 'results' / f'A4_validated_{terrain}.npz')['measurements']
    hip, wheel = m[:, 2:6], m[:, 6:8]
    dx = np.diff(m[:, 12]) / np.diff(m[:, 0])
    return row(f'Stairs {terrain} (3 rises)', f'A4 validated_{terrain}', np.abs(hip).max(),
               np.sqrt((hip ** 2).mean(axis=0)).max(), np.abs(wheel).max(), np.sqrt((wheel ** 2).mean(axis=0)).max(),
               float(np.percentile(np.abs(dx), 99.9)))


def main():
    a3 = ROOT / 'A3_Mode_Switching' / 'results'
    hips, wheels = ['hip_L_B', 'hip_L_C', 'hip_R_B', 'hip_R_C'], ['wheel_L', 'wheel_R']
    rows = [
        from_a2('push10', 'Stand, 10 N*s push', 0.0),
        from_a2('speed5', 'Flat 0 -> 5 m/s -> stop', 5.0),
        from_a2('speed10', 'Flat 0 -> 10 m/s', 10.0),
        from_a2('bumps5_skyhook', 'Rough road 5 m/s, skyhook', 5.0),
        from_trace(a3 / 'A3_lower_trace.csv', 'Retract + lower to hang', 'A3 lower', hips, wheels, 'v'),
        from_trace(a3 / 'A3_drive_trace.csv', 'Hanging drive 1 m/s', 'A3 drive', hips, wheels, 'v'),
        from_trace(a3 / 'A3_swing_trace.csv', 'Swing-up (1 s trajectory) + catch', 'A3 swing', hips, wheels, 'v'),
        from_a4('170_280'),
        from_a4('150_300'),
    ]
    OUT.mkdir(exist_ok=True)
    with (OUT / 'A1_motor_review.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    lines = ['| 任务 | 髋关节峰值 / RMS (N·m) | 轮子峰值 / RMS (N·m) | 轮速 (rpm) | 该转速下轮子可用峰值 (N·m) | 结论 |',
             '|---|---:|---:|---:|---:|---|']
    for r in rows:
        ok = r['hip_peak_ok'] and r['hip_rms_ok'] and r['wheel_peak_ok'] and r['wheel_rms_ok']
        lines.append(f"| {r['task']} | {r['hip_peak_Nm']} / {r['hip_rms_Nm']} | {r['wheel_peak_Nm']} / {r['wheel_rms_Nm']} | "
                     f"{r['wheel_rpm']} | {r['wheel_envelope_Nm_at_speed']} | {'满足' if ok else '超限'} |")
    lines.append('')
    lines.append(f"限值：AK10-9 额定 {HIP['rated']} / 峰值 {HIP['peak']} N·m；AK80-9 额定 {WHEEL['rated']} / 峰值 {WHEEL['peak']} N·m，"
                 '峰值再按转速–力矩包络打折。RMS 是整段记录的均方根，和额定值比较。')
    (OUT / 'A1_motor_review.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
