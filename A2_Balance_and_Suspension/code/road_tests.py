"""A2 road-driving tests: straight-line hold, rollover, top speed, and suspension comparison.

  python A2_Balance_and_Suspension/code/road_tests.py heading   # rough road with / without heading hold
  python A2_Balance_and_Suspension/code/road_tests.py rollover  # one-side 5 cm bump at 1/3/5 m/s
  python A2_Balance_and_Suspension/code/road_tests.py topspeed  # flat: hold 10..17 m/s; rough: 5..8 m/s
  python A2_Balance_and_Suspension/code/road_tests.py compare   # locked / passive / skyhook at 1, 3, 5 m/s
Each part writes results/A2_road_<part>.json; nothing else in results/ is overwritten.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate_a2 as ev  # noqa: E402

OUT = HERE.parent / 'results'
P = json.loads((HERE.parents[1] / '00_Shared' / 'Robot_Parameters_V2.json').read_text(encoding='utf-8'))
TRACK = P['parameters']['track']
COM_H = P['poses']['standing_inverted']['com_height']
TIP_DEG = math.degrees(math.atan(TRACK / 2 / COM_H))   # static roll angle at which the CoM passes a tyre


def keep(summary):
    keys = ('name', 'terrain', 'mode', 'speed_target_m_s', 'completed', 'duration_s', 'distance_m',
            'cruise_speed_error_rms_m_s', 'cruise_mean_abs_pitch_deg', 'max_abs_pitch_deg', 'max_abs_roll_deg',
            'max_abs_yaw_deg', 'max_abs_lateral_m', 'max_stroke_m', 'road_vertical_accel_rms_m_s2', 'heading_hold',
            'damping_ratio', 'stroke_guard')
    out = {k: summary.get(k) for k in keys}
    m = summary['motor_stats']
    out['hip_peak_Nm'] = max(v['peak'] for k, v in m.items() if k.startswith('hip'))
    out['wheel_peak_Nm'] = max(v['peak'] for k, v in m.items() if k.startswith('wheel'))
    out['wheel_rms_Nm'] = max(v['rms'] for k, v in m.items() if k.startswith('wheel'))
    return out


def run(name, **kw):
    start = time.time()
    s = keep(ev.run_case(name, **kw)['summary'])
    s['wall_s'] = round(time.time() - start, 1)
    print('ROAD', json.dumps(s), flush=True)
    return s


def rough(speed, mode, **kw):
    return dict(terrain='bumps', speed=speed, duration=18.0 / speed, rolling_start=True, mode=mode, **kw)


def heading():
    rows = []
    for v in (1.0, 3.0, 5.0):
        for hold in (True, False):
            rows.append(run(f'heading_{v:g}_{"on" if hold else "off"}', heading_hold=hold,
                            **rough(v, 'skyhook', stroke_guard=True)))
    return rows


def rollover():
    rows = []
    for v in (1.0, 3.0, 5.0):
        for mode in ('locked', 'velocity_target'):
            rows.append(run(f'oneside_{v:g}_{mode}', terrain='bumps', speed=v, duration=8.0 / max(v, 1.0) + 2,
                            rolling_start=True, mode=mode, single_side=True))
    return dict(static_tip_angle_deg=TIP_DEG, rows=rows)


def topspeed():
    flat = [run(f'flat_hold_{v:g}', terrain='flat', speed=v, duration=8.0, rolling_start=True)
            for v in (10.0, 12.0, 14.0, 15.0, 16.0, 17.0)]
    road = [run(f'rough_{v:g}_skyhook_guard', **rough(v, 'skyhook', stroke_guard=True))
            for v in (5.0, 6.0, 7.0, 8.0)]
    return dict(flat=flat, rough=road)


def compare():
    rows = []
    for v in (1.0, 3.0, 5.0):
        rows.append(run(f'cmp_{v:g}_locked', **rough(v, 'locked')))
        rows.append(run(f'cmp_{v:g}_passive', **rough(v, 'impedance', damping_ratio=0.25)))
        rows.append(run(f'cmp_{v:g}_skyhook', **rough(v, 'skyhook', stroke_guard=True)))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('part', choices=('heading', 'rollover', 'topspeed', 'compare'))
    args = parser.parse_args()
    result = {'heading': heading, 'rollover': rollover, 'topspeed': topspeed, 'compare': compare}[args.part]()
    (OUT / f'A2_road_{args.part}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
