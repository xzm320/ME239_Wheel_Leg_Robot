"""Phase 1: re-run representative A2/A3/A4 cases and compare with the committed results.

Writes only to Integration/results; the A2/A3/A4 result folders are not touched.
Usage: python Integration/reproduce.py a2|a3|a4 [--terrain 170_280]
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(exist_ok=True)


def plain(value):
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


def a2():
    sys.path.insert(0, str(ROOT / 'A2_Balance_and_Suspension' / 'code'))
    import evaluate_a2 as ev
    keys = ('completed', 'max_abs_pitch_deg', 'cruise_speed_error_rms_m_s',
            'road_vertical_accel_rms_m_s2', 'max_stroke_m')
    rows = {}
    for case in ('push10', 'bumps5_locked', 'bumps5_skyhook'):
        start = time.time()
        now = ev.run_case(case, **ev.CASES[case])['summary']
        saved = json.loads((ROOT / 'A2_Balance_and_Suspension' / 'results' / f'A2_{case}.json')
                           .read_text(encoding='utf-8'))['summary']
        rows[case] = {k: dict(now=plain(now.get(k)), saved=saved.get(k)) for k in keys}
        rows[case]['wall_s'] = round(time.time() - start, 1)
        print('A2', case, json.dumps(rows[case]), flush=True)
    return rows


def a3():
    sys.path.insert(0, str(ROOT / 'A3_Mode_Switching' / 'code'))
    import experiments as ex
    with open(ROOT / 'A3_Mode_Switching' / 'results' / 'A3_demos.csv', encoding='utf-8') as stream:
        saved = {row['kind']: row for row in csv.DictReader(stream)}
    keys = ('success', 'acceptance', 'final_mode', 'capture_s', 'hip_peak_Nm', 'travel_m',
            'hang_overshoot_deg', 'hang_settling_s', 'steady_angle_deg', 'steady_speed_mean_m_s')
    rows = {}
    for kind in ('lower', 'drive', 'swing', 'cycle'):
        start = time.time()
        metrics, _, _ = ex.trial(kind)
        rows[kind] = {k: dict(now=plain(metrics[k]), saved=saved[kind].get(k)) for k in keys if k in metrics}
        rows[kind]['wall_s'] = round(time.time() - start, 1)
        print('A3', kind, json.dumps(rows[kind]), flush=True)
    return rows


def a4(terrain):
    sys.path.insert(0, str(ROOT / 'A4_Stair_Climbing' / 'code'))
    from stair_sequence import StairSequence, V2Sim, initialize_stair_pose
    riser, tread = [int(x) / 1000 for x in terrain.split('_')]
    sim = V2Sim(terrain='stairs_' + terrain)
    obs = initialize_stair_pose(sim, riser)
    control = StairSequence(riser, tread, sim)
    peaks = np.zeros(6)
    done_at = None
    start = time.time()
    step = 0
    while True:
        joints, wheels, done = control.step(obs)
        obs = sim.step(joints, wheels)
        peaks = np.maximum(peaks, np.abs(np.r_[sim.data.ctrl[sim.hip_act], sim.data.ctrl[sim.wheel_act]]))
        step += 1
        if step % 2500 == 0:
            print(f'A4 {terrain} t={obs["t"]:.1f}s clock={control.clock:.1f} '
                  f'wheel_z={np.round(sim.data.xpos[sim.wheel_body, 2] - sim.r, 3).tolist()} '
                  f'wall={time.time() - start:.0f}s', flush=True)
        if done and done_at is None:
            done_at = obs['t']
        if done_at is not None and obs['t'] - done_at >= 2:
            break
        if control.failure or obs['t'] > 170 or obs['body_pos'][2] < .06:
            break
    heights = (sim.data.xpos[sim.wheel_body, 2] - sim.r).tolist()
    saved = json.loads((ROOT / 'A4_Stair_Climbing' / 'results' / f'A4_validated_{terrain}.json')
                       .read_text(encoding='utf-8'))
    row = dict(three_steps=dict(now=bool(np.all(np.abs(np.array(heights) - 3 * riser) < .01)),
                                saved=saved['three_steps']),
               final_heights=dict(now=heights, saved=saved['final_heights']),
               failure=dict(now=control.failure, saved=saved['failure']),
               actuator_peaks=dict(now=peaks.tolist(), saved=saved['actuator_peaks']),
               sim_time_s=float(obs['t']), wall_s=round(time.time() - start, 1))
    print('A4', terrain, json.dumps(row), flush=True)
    return {terrain: row}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('part', choices=('a2', 'a3', 'a4'))
    parser.add_argument('--terrain', default='170_280', choices=('150_300', '170_280'))
    args = parser.parse_args()
    rows = {'a2': a2, 'a3': a3}[args.part]() if args.part != 'a4' else a4(args.terrain)
    name = args.part if args.part != 'a4' else f'a4_{args.terrain}'
    (OUT / f'phase1_{name}.json').write_text(json.dumps(rows, indent=2, default=str), encoding='utf-8')


if __name__ == '__main__':
    main()
