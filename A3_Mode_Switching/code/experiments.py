"""Reproducible full-model A3 experiments (run from any working directory)."""
import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

# Tiny control matrices do not benefit from a BLAS thread pool in each worker.
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
from controllers import V2Sim, ModeSwitcher, Mode, wrap

OUT = Path(__file__).resolve().parents[1] / 'results'


def trial(kind='swing', method='trajectory', duration=1., seed=0, randomize=False, video=False, horizon=None):
    sim = V2Sim()
    rng = np.random.default_rng(seed)
    pose = 'stand' if kind in ('cycle', 'lower') else ('hang' if kind == 'drive' else 'compact')
    theta = float(rng.normal(0, np.deg2rad(1))) if randomize else 0.
    obs = sim.reset(pose=pose, theta=theta+(np.pi if kind == 'swing' else 0), seed=seed, randomize=randomize)
    if randomize:
        sim.data.qvel[4] = rng.normal(0, 0.05)
    initial = Mode.SWING if kind == 'swing' else (Mode.HANG if kind == 'drive' else Mode.UPRIGHT)
    ctrl = ModeSwitcher(sim, initial, method, duration)
    writer = None; next_frame = 0.
    if video:
        import imageio.v2 as imageio
        writer = imageio.get_writer(str(OUT/f'A3_{kind}.mp4'), fps=20, macro_block_size=1)
    rows = []; no_reaction_peak = 0.; requested_peak = 0.
    horizon = horizon or {'swing': 7, 'lower': 7, 'drive': 18, 'cycle': 22}[kind]
    swing_start = 0. if kind == 'swing' else None
    for _ in range(round(horizon/sim.dt_ctrl)):
        t = obs['t']
        command = {}
        if kind in ('lower', 'cycle'):
            command['target'] = 'hang' if t < 9 else 'upright'
        if kind == 'drive':
            command['v_ref'] = 1. if 1 < t < 15 else 0.
        tj, tw, mode = ctrl.step(obs, command)
        if mode == 'swing' and swing_start is None:
            swing_start = t
        obs = sim.step(tj, tw)
        s = sim.wip_state(obs)
        applied = np.r_[sim.data.ctrl[sim.hip_act], sim.data.ctrl[sim.wheel_act]]
        no_reaction = applied[:4].copy()
        for side in range(2):
            qb, qc = obs['joint_q'][side*2:side*2+2]
            h = 1e-5
            jw = np.array([wrap(sim.fb.passive(qb+h,qc)[2]-sim.fb.passive(qb-h,qc)[2]),
                           wrap(sim.fb.passive(qb,qc+h)[2]-sim.fb.passive(qb,qc-h)[2])])/(2*h)
            no_reaction[side*2:side*2+2] -= jw*applied[4+side]
        no_reaction_peak = max(no_reaction_peak, float(abs(no_reaction).max()))
        requested_peak = max(requested_peak, float(abs(ctrl.inverse.requested_hips).max()))
        xtruth = float(sim.data.xpos[sim.wheel_body, 0].mean())
        contacts = obs['contacts']
        body_contact = any(v > 1 and not n.startswith('tire') for n, v in contacts.items())
        rows.append([obs['t'], *s, xtruth, *applied, mode, body_contact])
        if writer is not None and obs['t'] >= next_frame:
            from PIL import Image, ImageDraw
            frame = Image.fromarray(sim.render('chase', width=640, height=360))
            ImageDraw.Draw(frame).text((12,12), f'A3 {kind} | {obs["t"]:.2f} s | {mode}', fill='black', stroke_width=1, stroke_fill='white')
            writer.append_data(np.asarray(frame)); next_frame += .05
        if mode == 'fault':
            break
    a = np.array([r[:12] for r in rows], float)
    final = a[-1]
    caught = ctrl.caught_at
    # Include the entire measured braking phase; no analytic stopping-distance substitution.
    stopped = bool(abs(final[3]) < .08 and abs(final[4]) < .15)
    stable = bool(abs(wrap(final[2])) < np.deg2rad(5) and stopped)
    collision = any(r[13] for r in rows)
    hip = float(np.abs(a[:, 6:10]).max())
    travel = float(np.ptp(a[:, 5]))
    metrics = dict(kind=kind, method=method, duration=duration, seed=seed,
                   capture_s=None if caught is None else caught-(swing_start or 0),
                   hip_peak_Nm=hip, wheel_total_peak_Nm=float(abs(a[:, 10]+a[:, 11]).max()),
                   travel_m=travel, final_speed_m_s=float(final[3]), stopped=stopped,
                   stable=stable, body_collision=collision, final_mode=ctrl.mode.value,
                   success=bool(stable and caught is not None and not collision),
                   acceptance=bool(stable and caught is not None and caught-(swing_start or 0) < 2 and travel < 1 and hip <= sim.env_hip[3] and not collision))
    metrics.update(hip_without_AO_reaction_peak_Nm=no_reaction_peak, hip_requested_peak_Nm=requested_peak)
    if kind == 'lower':
        e = np.abs(wrap(a[:,2]-np.pi))
        entered = next((ev['t'] for ev in ctrl.events if ev['target']=='lower'), None)
        end = (entered+1.0) if entered is not None else horizon
        after = a[:,0] >= end
        overshoot = float(np.rad2deg(e[after].max())) if after.any() else float('inf')
        outside = a[after & (e >= np.deg2rad(5)),0]
        settle = float(outside[-1]-end) if len(outside) else 0.
        metrics.update(hang_overshoot_deg=overshoot, hang_settling_s=settle)
        metrics['success'] = bool(ctrl.mode==Mode.HANG and not collision)
        metrics['acceptance'] = bool(metrics['success'] and overshoot<30 and settle<2 and hip<=sim.env_hip[3])
    elif kind == 'drive':
        steady = (a[:,0]>=13)&(a[:,0]<15)
        angle = float(np.rad2deg(abs(wrap(a[steady,2]-np.pi))).max())
        metrics.update(steady_angle_deg=angle, steady_speed_mean_m_s=float(a[steady,3].mean()))
        metrics['success'] = bool(ctrl.mode==Mode.HANG and not collision)
        metrics['acceptance'] = bool(metrics['success'] and angle<10 and hip<=sim.env_hip[3])
    elif kind == 'cycle':
        metrics['acceptance'] = bool(metrics['success'] and hip<=sim.env_hip[3])
    if randomize:
        metrics.update(sim.randomized, initial_theta_rad=theta)
    if video:
        writer.close()
        metrics['video'] = f'A3_{kind}.mp4'
    if sim._renderer is not None:
        sim._renderer.close()
    return metrics, rows, ctrl


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def save_trace(name, rows):
    with (OUT/f'A3_{name}_trace.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['t','x','theta','v','omega','x_truth','hip_L_B','hip_L_C','hip_R_B','hip_R_C','wheel_L','wheel_R','mode','body_contact'])
        w.writerows(rows)


def randomized_trial(seed, method='trajectory'):
    return trial(seed=seed, method=method, randomize=True)[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--suite', choices=['smoke','compare','monte-carlo','demos','all'], default='smoke')
    p.add_argument('--trials', type=int, default=100)
    p.add_argument('--video', action='store_true')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--method', choices=['trajectory','energy'], default='trajectory')
    args = p.parse_args(); OUT.mkdir(exist_ok=True)
    if args.suite in ('smoke', 'compare', 'all'):
        results = []
        settings = [('trajectory', 1.)] if args.suite == 'smoke' else [('energy',1.)]+[('trajectory', t) for t in (.5,.8,1.,1.5,3.)]
        for method, duration in settings:
            m, rows, ctrl = trial(method=method, duration=duration)
            print(json.dumps(m), flush=True); results.append(m)
            name = f'{method}_{duration:g}'
            save_trace(name, rows)
            (OUT/f'A3_{name}_events.json').write_text(json.dumps(ctrl.events, indent=2), encoding='utf-8')
        write_csv(OUT/'A3_comparison.csv', results)
        gains = {n: dict(K=b.K.tolist(), P=b.P.tolist(), c=b.c) for n,b in ctrl.balance.items()}
        gains['hang_drive'] = dict(K=ctrl.hang.K.tolist(), P=ctrl.hang.P.tolist(), c=ctrl.hang.c)
        (OUT/'A3_gains.json').write_text(json.dumps(gains, indent=2), encoding='utf-8')
    if args.suite in ('monte-carlo','all'):
        results = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(partial(randomized_trial, method=args.method), seed) for seed in range(args.trials)]):
                results.append(future.result())
                if len(results) % 10 == 0:
                    print(f'Monte Carlo {len(results)}/{args.trials}: {sum(r["acceptance"] for r in results)} accepted', flush=True)
                filename = 'A3_monte_carlo.csv' if args.method=='trajectory' else 'A3_monte_carlo_energy.csv'
                write_csv(OUT/filename, sorted(results, key=lambda r:r['seed']))
    if args.suite in ('demos','all'):
        results = []
        for kind in ('lower','drive','swing','cycle'):
            m, rows, ctrl = trial(kind, video=args.video)
            print(json.dumps(m), flush=True); results.append(m); save_trace(kind, rows)
            (OUT/f'A3_{kind}_events.json').write_text(json.dumps(ctrl.events, indent=2), encoding='utf-8')
        write_csv(OUT/'A3_demos.csv', results)


if __name__ == '__main__':
    main()
