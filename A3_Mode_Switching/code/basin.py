"""Empirical full-model attraction slice, x=v=0; not a global certificate."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import csv
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from controllers import V2Sim, BalanceController, FullModelInverse
from experiments import OUT


def sample(pair):
    theta, omega = pair
    sim = V2Sim()
    obs = sim.reset('compact', theta=theta)
    height = sim.P['parameters']['d_flip']
    sim.data.qvel[0] = height*np.cos(theta)*omega
    sim.data.qvel[2] = -height*np.sin(theta)*omega
    sim.data.qvel[4] = omega
    sim.data.qvel[sim.wheel_dadr] = -omega
    import mujoco
    mujoco.mj_forward(sim.model, sim.data)
    ctrl = BalanceController(sim); inv = FullModelInverse(sim)
    obs = sim.observe(); safe = True
    for _ in range(round(3/sim.dt_ctrl)):
        s = sim.wip_state(obs)
        hips, wheels = inv.solve(obs, sim.pose_q('compact'), wheel=ctrl(s, np.zeros(4)))
        obs = sim.step(hips, wheels)
        if abs(s[1]) > np.pi/2:
            safe = False; break
    s = sim.wip_state(obs)
    return [theta, omega, bool(safe and abs(s[1])<np.deg2rad(5) and abs(s[3])<.3)]


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    points = [(t,w) for t in np.deg2rad(np.linspace(-40,40,7)) for w in np.linspace(-4,4,7)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(sample, points))
    with (OUT/'A3_basin.csv').open('w',newline='',encoding='utf-8') as f:
        writer = csv.writer(f); writer.writerow(['theta','omega','converged']); writer.writerows(rows)
    print(f'Full-model basin: {sum(r[2] for r in rows)}/{len(rows)} converged')
