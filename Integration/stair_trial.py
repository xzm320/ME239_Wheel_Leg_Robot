"""A4 stair trials with the new options (lift mode, heading hold, schedule).

--start floor   : A4's own K0 in front of the first riser, climb --levels rises (max 3)
--start landing : K0 in front of the riser onto the top landing, climb that one rise
Only torques act after the single initial placement. Results go to Integration/results.
Usage: python Integration/stair_trial.py --terrain 170_280 --start landing --lift together --yaw-hold --schedule fast_together
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mission  # noqa: E402  (sets the A2/A3/A4 import paths)
from stair_sequence import StairSequence, initialize_stair_pose  # noqa: E402
from controllers import ModeSwitcher, Mode  # noqa: E402  (A3)
from v2sim import V2Sim  # noqa: E402


def place_k0(sim, x_axle, hip_bias=mission.HIP_BIAS):
    """A4's initialize_stair_pose with the axle x as a parameter."""
    sim.stair_hip_bias = hip_bias
    sim.reset(pose='hang', x0=x_axle)
    q = sim.fb.ik([hip_bias, -sim.P['parameters']['d_hang']])
    ra, rd, _ = sim.fb.passive(*q)
    sim.data.qpos[0] += hip_bias
    for side, suffix in enumerate(('L', 'R')):
        sim.data.qpos[sim.hip_qadr[2 * side:2 * side + 2]] = q
        sim.data.qpos[sim.pas_qadr['A_' + suffix]] = ra
        sim.data.qpos[sim.pas_qadr['D_' + suffix]] = rd
    mujoco.mj_forward(sim.model, sim.data)
    return sim.observe()


def run(terrain, start, levels, lift, yaw_hold, schedule, top_landing=False, tag='', top_offset=None):
    riser, tread = [int(x) / 1000 for x in terrain.split('_')]
    sim = V2Sim(terrain='stairs_' + terrain)
    model = sim.model
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or '' for i in range(model.ngeom)]
    total = sum(n.startswith('stair_') for n in names)
    if start == 'landing':
        landing = names.index(f'stair_{total - 1}')
        front = float(model.geom_pos[landing][0] - model.geom_size[landing][0])
        obs = place_k0(sim, front - math.sqrt(sim.r ** 2 - (sim.r - riser) ** 2))
        first, levels = total - 1, 1
    else:
        obs = initialize_stair_pose(sim, riser)
        first, levels = 0, min(levels, 3)
    stairs = StairSequence(riser, tread, sim, lift=lift, yaw_hold=yaw_hold, schedule=schedule,
                            top_landing=top_landing, top_offset=top_offset)
    stairs.gates = [(40 * i + t, i + first, t) for i in range(3) for t in (15, 23, 32, 37, 40)]
    handover = start == 'landing' and top_landing
    target_clock, settle = (33.0 if handover else 40.0 * levels), None
    peaks = np.zeros(6)
    max_yaw = max_pitch = max_roll = max_y = 0.0
    level_times = []
    trace, next_row = [], 0.0
    t0, wall = float(obs['t']), time.time()
    while True:
        if settle is None and stairs.clock >= target_clock - 1e-9:
            stairs.pause()
            settle = obs['t']
        before = int(stairs.clock // 40)
        joints, wheels, _ = stairs.step(obs)
        if int(stairs.clock // 40) > before:
            level_times.append(float(obs['t']) - t0 - sum(level_times))
        obs = sim.step(joints, wheels)
        peaks = np.maximum(peaks, np.abs(np.r_[sim.data.ctrl[sim.hip_act], sim.data.ctrl[sim.wheel_act]]))
        rotation = sim.data.xmat[sim.torso].reshape(3, 3)
        pitch_roll = np.degrees(np.arctan2(rotation[2, :2], -rotation[2, 2]))
        max_pitch, max_roll = max(max_pitch, abs(pitch_roll[0])), max(max_roll, abs(pitch_roll[1]))
        max_yaw = max(max_yaw, abs(math.degrees(((stairs.heading() - stairs.yaw_ref + math.pi) % (2 * math.pi)) - math.pi)))
        max_y = max(max_y, abs(float(obs['body_pos'][1])))
        if obs['t'] >= next_row:
            c = obs['contacts']
            trace.append([round(float(obs['t']) - t0, 3), round(stairs.clock, 3),
                          round(math.degrees(((stairs.heading() - stairs.yaw_ref + math.pi) % (2 * math.pi)) - math.pi), 2),
                          round(float(pitch_roll[0]), 2), round(float(pitch_roll[1]), 2),
                          *[round(float(v), 2) for v in sim.data.ctrl[sim.wheel_act]],
                          round(c.get('tire_L', 0), 1), round(c.get('tire_R', 0), 1),
                          round(c.get('lid_pad', 0) + c.get('body_box', 0), 1),
                          round(float(obs['body_pos'][0]), 4), *[round(float(v), 4) for v in sim.data.xpos[sim.wheel_body, 0]]])
            next_row = obs['t'] + 0.1
        if stairs.failure or (settle is not None and obs['t'] - settle > (0.2 if handover else 2)) or obs['t'] - t0 > 60 * levels + 20:
            break
    a3_info = None
    if handover and settle is not None and not stairs.failure:
        sim.model.opt.timestep, sim.n_sub = 0.001, round(sim.dt_ctrl / 0.001)
        switcher = ModeSwitcher(sim, Mode.HANG)
        t_a3 = obs['t']
        while obs['t'] - t_a3 < 6.0:
            joints, wheels, mode = switcher.step(obs, {})
            obs = sim.step(joints, wheels)
            rotation = sim.data.xmat[sim.torso].reshape(3, 3)
            pitch_roll = np.degrees(np.arctan2(rotation[2, :2], -rotation[2, 2]))
            max_yaw = max(max_yaw, abs(math.degrees(((stairs.heading() - stairs.yaw_ref + math.pi) % (2 * math.pi)) - math.pi)))
            peaks = np.maximum(peaks, np.abs(np.r_[sim.data.ctrl[sim.hip_act], sim.data.ctrl[sim.wheel_act]]))
            if mode == 'fault':
                break
        s_end = sim.wip_state(obs)
        a3_info = dict(final_mode=mode, hang_angle_error_deg=math.degrees(((s_end[1] - math.pi + math.pi) % (2 * math.pi)) - math.pi),
                       speed_m_s=float(s_end[2]), body_hanging=bool(sim.data.xmat[sim.torso].reshape(3, 3)[2, 2] < -0.95))
    if settle is not None and len(level_times) < levels:
        level_times.append(float(settle) - t0 - sum(level_times))
    axle_z = float(sim.data.xpos[sim.wheel_body, 2].mean() - sim.r)
    target_z = (first + levels) * riser
    result = dict(terrain=terrain, start=start, levels=levels, lift=lift, yaw_hold=yaw_hold, schedule=schedule,
                  top_landing=top_landing, top_offset=top_offset,
                  success=bool(abs(axle_z - target_z) < 0.02 and not stairs.failure and settle is not None
                               and (a3_info is None or (a3_info['final_mode'] == 'hang' and a3_info['body_hanging']))),
                  axle_z_m=axle_z, target_z_m=target_z, failure=stairs.failure,
                  seconds_per_level=[round(t, 2) for t in level_times],
                  max_abs_yaw_deg=max_yaw, max_abs_pitch_dev_deg=max_pitch, max_abs_roll_deg=max_roll,
                  max_abs_body_y_m=max_y, actuator_peaks_Nm=peaks.tolist(),
                  gate_waits_s=[round(g['wait'], 3) for g in stairs.gate_events], a3_handover=a3_info,
                  sim_s=float(obs['t']) - t0, wall_s=round(time.time() - wall, 1))
    print('STAIR', json.dumps(result), flush=True)
    header = 't,clock,yaw_deg,pitch_deg,roll_deg,wheel_L_Nm,wheel_R_Nm,F_tire_L,F_tire_R,F_body,body_x,wheel_L_x,wheel_R_x'
    with (mission.OUT / f'stair_trace_{terrain}_{start}{tag}.csv').open('w', encoding='utf-8') as stream:
        stream.write(header + '\n' + '\n'.join(','.join(str(v) for v in r) for r in trace) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--terrain', default='170_280', choices=('150_300', '170_280'))
    parser.add_argument('--start', default='landing', choices=('floor', 'landing'))
    parser.add_argument('--levels', type=int, default=3)
    parser.add_argument('--lift', default='sequential', choices=('sequential', 'together'))
    parser.add_argument('--no-yaw-hold', action='store_true')
    parser.add_argument('--schedule', default='fast_sequential', choices=tuple(StairSequence.SCHEDULES))
    parser.add_argument('--top-landing', action='store_true', help='hold the upper tyre on a top landing')
    parser.add_argument('--tag', default='')
    parser.add_argument('--top-offset', type=float)
    args = parser.parse_args()
    result = run(args.terrain, args.start, args.levels, args.lift, not args.no_yaw_hold, args.schedule, args.top_landing,
                 args.tag, args.top_offset)
    name = (f'stair_{args.terrain}_{args.start}_{args.lift}{"" if not args.no_yaw_hold else "_noyaw"}{"_top" if args.top_landing else ""}_{args.schedule}.json')
    (mission.OUT / name).write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
