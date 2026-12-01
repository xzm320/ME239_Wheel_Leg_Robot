"""Full-mission integration of A2, A3 and A4 on the shared MuJoCo model.

Segment A (terrain 'bumps'): upright driving over the rough road with A2's
balance controller and skyhook legs, then stop. A locked-leg run on the same
road is the baseline.

Segment B (terrain 'stairs_<riser>_<tread>'): upright approach with A2's
balance -> A3 retract + lower to hang -> A3 hanging drive up to the first
stair nose -> A4 climbs every rise up to the top landing -> A3 swing-up to
upright -> upright drive away and stop.

The shared model has no world that contains both the rough road and the
stairs, so the two segments run in separate worlds; both segments end/start
standing still upright on flat ground.

Only torques are applied while running; the state is set once at reset.
Outputs go to Integration/results (the A2/A3/A4 folders are not modified).
Usage: python Integration/mission.py [--segment A|B|all] [--terrain 170_280] [--video]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / '00_Shared'))
sys.path.insert(0, str(ROOT / 'A2_Balance_and_Suspension' / 'code'))
sys.path.insert(0, str(ROOT / 'A3_Mode_Switching' / 'code'))
sys.path.insert(0, str(ROOT / 'A4_Stair_Climbing' / 'code'))

from v2sim import V2Sim  # noqa: E402
from controller import BalanceController as A2Balance  # noqa: E402  (A2)
from controllers import ModeSwitcher, Mode  # noqa: E402  (A3)
from stair_sequence import StairSequence  # noqa: E402  (A4)
import evaluate_a2  # noqa: E402  (A2 trial runner)

HIP_BIAS = 0.03  # A4's forward torso bias in hang (stair_sequence.initialize_stair_pose)


def plain(value):
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


# --------------------------------------------------------------------------- A
def segment_a(speed=1.5):
    """Rough road with A2: accelerate, cross the road, brake to a stop."""
    results = {}
    for mode in ('locked', 'skyhook'):
        start = time.time()
        run = evaluate_a2.run_case(f'mission_bumps_{mode}', terrain='bumps', speed=speed, duration=20.0,
                                   decel_at=10.0, mode=mode, stroke_guard=(mode == 'skyhook'))
        summary = run['summary']
        trace = run['trace']
        final_speed = trace['speed_m_s'][-1]
        results[mode] = dict(completed=summary['completed'], distance_m=summary['distance_m'],
                             final_speed_m_s=final_speed,
                             road_vertical_accel_rms_m_s2=summary['road_vertical_accel_rms_m_s2'],
                             max_abs_pitch_deg=summary['max_abs_pitch_deg'],
                             cruise_speed_error_rms_m_s=summary['cruise_speed_error_rms_m_s'],
                             max_stroke_m=summary['max_stroke_m'], motor_stats=summary['motor_stats'],
                             wall_s=round(time.time() - start, 1))
        print('A', mode, json.dumps(plain(results[mode])), flush=True)
    locked = results['locked']['road_vertical_accel_rms_m_s2']
    active = results['skyhook']['road_vertical_accel_rms_m_s2']
    results['vibration_reduction_pct'] = 100 * (1 - active / locked) if locked else None
    results['speed_m_s'] = speed
    return results


# --------------------------------------------------------------------------- B
class Recorder:
    def __init__(self, sim, video_path=None):
        self.sim = sim
        self.rows = []
        self.events = []
        self.phase = None
        self.peaks = {}
        self.writer = None
        self.next_frame = 0.0
        self.next_row = 0.0
        if video_path is not None:
            import imageio.v2 as imageio
            self.writer = imageio.get_writer(str(video_path), fps=20, macro_block_size=1)

    def enter(self, phase, obs, **info):
        self.phase = phase
        event = dict(t=float(obs['t']), phase=phase, axle_x=self.axle()[0], axle_z=self.axle()[1],
                     body_y=float(obs['body_pos'][1]), **info)
        self.events.append(plain(event))
        print('B', json.dumps(self.events[-1]), flush=True)

    def axle(self):
        wheels = self.sim.data.xpos[self.sim.wheel_body]
        return float(wheels[:, 0].mean()), float(wheels[:, 2].mean() - self.sim.r)

    def log(self, obs, mode_label):
        sim = self.sim
        applied = np.abs(np.r_[sim.data.ctrl[sim.hip_act], sim.data.ctrl[sim.wheel_act]])
        peak = self.peaks.setdefault(self.phase, np.zeros(6))
        np.maximum(peak, applied, out=peak)
        t = float(obs['t'])
        if t >= self.next_row:
            rotation = sim.data.xmat[sim.torso].reshape(3, 3)
            x, z = self.axle()
            self.rows.append([t, self.phase, mode_label, x, z, float(sim.wip_state(obs)[1]),
                              float(rotation[2, 2]), float(obs['body_pos'][1]),
                              float(sim.body_yaw(obs['imu_quat'])), *applied.tolist()])
            self.next_row = t + 0.01
        if self.writer is not None and t >= self.next_frame:
            from PIL import Image, ImageDraw
            frame = Image.fromarray(sim.render('chase', 640, 360))
            ImageDraw.Draw(frame).text((12, 12), f'{t:6.2f} s | {self.phase} | {mode_label}', fill='black',
                                       stroke_width=1, stroke_fill='white')
            self.writer.append_data(np.asarray(frame))
            self.next_frame = t + 0.05

    def close(self):
        if self.writer is not None:
            self.writer.close()


def segment_b(riser=0.17, tread=0.28, video=False, approach_speed=0.5, stairs_schedule='fast_sequential',
              stairs_yaw_hold=True):
    terrain = f'stairs_{round(riser * 1000)}_{round(tread * 1000)}'
    sim = V2Sim(terrain=terrain)
    model = sim.model
    geom = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i): i for i in range(model.ngeom)}
    levels = sum(1 for n in geom if n and n.startswith('stair_'))   # rises from the floor to the landing
    first, landing = geom['stair_0'], geom[f'stair_{levels - 1}']
    stair_front = float(model.geom_pos[first][0] - model.geom_size[first][0])
    landing_end = float(model.geom_pos[landing][0] + model.geom_size[landing][0])
    nose = math.sqrt(sim.r ** 2 - (sim.r - riser) ** 2)
    k0_x = stair_front - nose                   # axle x when the tyre touches the first stair nose
    landing_z = levels * riser

    x0 = k0_x - 4.0
    obs = sim.reset(pose='stand', x0=x0)
    dt_default, nsub_default = model.opt.timestep, sim.n_sub
    a2 = A2Balance(sim)

    def a2_callback(o, s_ref, leg_pose):
        return a2.balance_ctrl(o, s_ref, leg_pose)

    def make_switcher(initial):
        return ModeSwitcher(sim, initial, balance_ctrl=a2_callback)

    def a3_step(sw, o, command):
        # A3's capture ellipsoid belongs to A3's own compact LQR, so CATCH keeps
        # A3's gains; UPRIGHT driving uses A2's scheduled LQR through the callback.
        if sw.mode == Mode.CATCH:
            sw.balance_ctrl = None
            try:
                return sw.step(o, command)
            finally:
                sw.balance_ctrl = a2_callback
        return sw.step(o, command)

    switcher = make_switcher(Mode.UPRIGHT)
    rec = Recorder(sim, OUT / f'mission_B_{terrain}.mp4' if video else None)
    result = dict(terrain=terrain, levels_to_landing=levels, landing_height_m=landing_z,
                  stair_front_x_m=stair_front, k0_axle_x_m=k0_x, landing_end_x_m=landing_end,
                  start_axle_x_m=x0)
    failure = None
    wall = time.time()

    joints_wheels_before_handoff = (np.zeros(4), np.zeros(2))

    def run_a3(command_fn, until, max_s, label):
        nonlocal obs, failure, joints_wheels_before_handoff
        t_start = obs['t']
        while obs['t'] - t_start < max_s:
            joints, wheels, mode = a3_step(switcher, obs, command_fn(obs))
            joints_wheels_before_handoff = (np.asarray(joints, float), np.asarray(wheels, float))
            obs = sim.step(joints, wheels)
            rec.log(obs, mode)
            if mode == 'fault':
                failure = f'A3 fault during {label}'
                return False
            if until(obs, mode):
                return True
        failure = f'timeout during {label}'
        return False

    # 1. stand, then a short upright approach on A2's balance controller
    rec.enter('B1_upright_approach', obs, controller='A3 UPRIGHT + A2 balance_ctrl')
    stop_at = k0_x - 3.0          # leaves room for retract + lowering (about 1.2 m forward travel)
    ok = run_a3(lambda o: {'v_ref': approach_speed if sim.wip_state(o)[0] < stop_at else 0.0},
                lambda o, m: o['t'] > 1 and sim.wip_state(o)[0] >= stop_at and abs(sim.wip_state(o)[2]) < 0.05,
                30, 'upright approach')
    # 2. A3: retract and lower to hang
    if ok:
        rec.enter('B2_lower_to_hang', obs, controller='A3 RETRACT/LOWER')
        ok = run_a3(lambda o: {'target': 'hang'}, lambda o, m: m == 'hang', 10, 'lowering')
    # 3. A3: hanging drive to the first stair nose (wheel odometry + known stair position)
    if ok:
        rec.enter('B3_hang_drive_to_stair', obs, controller='A3 HANG hang_drive_ctrl')
        hold = {'t': None}

        def drive_cmd(o):
            x = sim.wip_state(o)[0]
            return {'v_ref': 0.3 if x < k0_x - 0.25 else (0.08 if x < k0_x - 0.03 else 0.0)}

        def arrived(o, m):
            s = sim.wip_state(o)
            if s[0] >= k0_x - 0.03:
                hold['t'] = o['t'] if hold['t'] is None else hold['t']
                return o['t'] - hold['t'] > 1.5 and abs(s[2]) < 0.03 and abs(s[3]) < 0.1
            return False
        ok = run_a3(drive_cmd, arrived, 40, 'hang drive')
        result['handoff_odometry_x_m'] = float(sim.wip_state(obs)[0])
        result['handoff_true_axle_x_m'] = rec.axle()[0]
    # 4. A4: climb every rise up to the landing; one StairSequence covers at most three rises
    if ok:
        done, yaw_ref = 0, None
        last_joints, last_wheels = joints_wheels_before_handoff
        handoff_t = obs['t']
        while done < levels and ok:
            # The rise onto the landing runs on its own so A4's top-landing hold applies only there.
            batch = 1 if done == levels - 1 else min(3, levels - 1 - done)
            top = done + batch == levels
            rec.enter(f'B4_climb_{done + 1}_to_{done + batch}', obs, controller='A4 StairSequence')
            # Normal rises use the chosen schedule; the rise onto the landing keeps A4's original timing.
            stairs = StairSequence(riser, tread, sim, yaw_hold=stairs_yaw_hold,
                                   schedule='original' if top else stairs_schedule,
                                   top_landing=top)   # sets the 0.1 ms physics step
            # Gate heights are absolute in A4; shift them to the rises this instance climbs.
            stairs.gates = [(40 * i + t, i + done, t) for i in range(3) for t in (15, 23, 32, 37, 40)]
            if done == 0:
                yaw_ref = stairs.yaw_ref
            stairs.yaw_ref = yaw_ref
            # On the landing A4 stops at 33 s (both tyres up) and A3's hanging controller takes over.
            target_clock = 33.0 if top else 40.0 * batch
            settle = None
            while True:
                if settle is None and stairs.clock >= target_clock - 1e-9:
                    stairs.pause()
                    settle = obs['t']
                if done == 0:
                    # A3 leaves the torso centred under the axle; A4 expects it 30 mm forward.
                    u = min(1.0, stairs.clock / 1.0)
                    sim.stair_hip_bias = HIP_BIAS * u ** 3 * (10 - 15 * u + 6 * u * u)
                joints, wheels, _ = stairs.step(obs)
                blend = min(1.0, (obs['t'] - handoff_t) / 0.5)
                if blend < 1.0:
                    joints = blend * joints + (1 - blend) * last_joints
                    wheels = blend * wheels + (1 - blend) * last_wheels
                obs = sim.step(joints, wheels)
                rec.log(obs, f'A4 clock {stairs.clock:.1f}')
                if stairs.failure:
                    failure, ok = f'A4: {stairs.failure}', False
                    break
                # Stair half-width 1.0 m minus half the track: a wheel leaves the tread past ~0.77 m.
                if obs['body_pos'][2] < 0.06 or abs(obs['body_pos'][1]) > 0.7:
                    failure, ok = 'A4: body dropped or slid sideways past 0.7 m', False
                    break
                if settle is not None and obs['t'] - settle > (0.2 if top else 1.0):
                    break
            done += batch
            if ok:
                rec.enter('B4_rises_done', obs, rises=done, gate_events=plain(stairs.gate_events))
        model.opt.timestep, sim.n_sub = dt_default, nsub_default
        result['axle_height_after_climb_m'] = rec.axle()[1]
        result['reached_landing'] = bool(ok and abs(rec.axle()[1] - landing_z) < 0.02)
        if ok and not result['reached_landing']:
            failure, ok = 'climb finished but the axle is not on the landing', False
    # 5. A3: hang on the landing, then swing up, catch and extend
    if ok:
        rec.enter('B5_swing_up', obs, controller='A3 HANG -> PREPARE/SWING/CATCH/EXTEND')
        switcher = make_switcher(Mode.HANG)
        settle_start = obs['t']
        ok = run_a3(lambda o: {} if o['t'] - settle_start < 3.0 else {'target': 'upright'},
                    lambda o, m: m == 'upright', 15, 'swing-up')
        result['swing_events'] = plain(switcher.events)
    # 6. upright drive away on the landing and stop
    if ok:
        rec.enter('B6_upright_drive_away', obs, controller='A3 UPRIGHT + A2 balance_ctrl')
        t_start = obs['t']
        ok = run_a3(lambda o: {'v_ref': 0.4 if o['t'] - t_start < 2.0 else 0.0},
                    lambda o, m: o['t'] - t_start > 6.0, 8, 'drive away')
    rec.enter('B_end', obs)
    rec.close()
    rotation = sim.data.xmat[sim.torso].reshape(3, 3)
    result.update(success=bool(ok), failure=failure, final_mode=switcher.mode.value,
                  final_axle=list(rec.axle()), final_body_upright=bool(rotation[2, 2] > 0.95),
                  sim_time_s=float(obs['t']), wall_s=round(time.time() - wall, 1),
                  events=rec.events,
                  phase_peak_torques_Nm={k: dict(hips=float(v[:4].max()), wheels=float(v[4:].max()))
                                         for k, v in rec.peaks.items()})
    with (OUT / f'mission_B_{terrain}_trace.csv').open('w', encoding='utf-8') as stream:
        stream.write('t,phase,mode,axle_x,axle_z,theta,R22,body_y,yaw,hip_L_B,hip_L_C,hip_R_B,hip_R_C,wheel_L,wheel_R\n')
        for row in rec.rows:
            stream.write(','.join(str(v) for v in row) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--segment', default='all', choices=('A', 'B', 'all'))
    parser.add_argument('--terrain', default='170_280', choices=('150_300', '170_280'))
    parser.add_argument('--video', action='store_true')
    parser.add_argument('--stairs-schedule', default='fast_sequential', choices=('original', 'fast_sequential'))
    parser.add_argument('--no-stairs-yaw-hold', action='store_true')
    args = parser.parse_args()
    report = {}
    if args.segment in ('A', 'all'):
        report['segment_A_rough_road'] = segment_a()
    if args.segment in ('B', 'all'):
        riser, tread = [int(x) / 1000 for x in args.terrain.split('_')]
        report['segment_B_stairs'] = segment_b(riser, tread, video=args.video, stairs_schedule=args.stairs_schedule,
                                               stairs_yaw_hold=not args.no_stairs_yaw_hold)
    path = OUT / f'mission_{args.segment}_{args.terrain}.json'
    path.write_text(json.dumps(plain(report), indent=2), encoding='utf-8')
    print('saved', path, flush=True)


if __name__ == '__main__':
    main()
