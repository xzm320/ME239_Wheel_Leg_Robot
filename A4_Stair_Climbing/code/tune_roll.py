"""Check loaded-body roll compensation and static contact transitions."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from stair_sequence import StairSequence,V2Sim,initialize_stair_pose
from contact_qp import solve

def trial(case):
    label,gain=case;h,t=[int(x)/1000 for x in label.split('_')]
    sim=V2Sim(terrain='stairs_'+label);obs=initialize_stair_pose(sim,h)
    control=StairSequence(h,t,sim);control.roll_gain=gain
    peak=np.zeros(2);forces=0.;air=0;torque=np.zeros(6);checks=[]
    for k in range(22500):
        tj,tw,_=control.step(obs);obs=sim.step(tj,tw)
        R=sim.data.xmat[sim.torso].reshape(3,3)
        peak=np.maximum(peak,abs(np.degrees(np.arctan2(R[2,:2],-R[2,2]))))
        torque=np.maximum(torque,abs(np.r_[sim.data.ctrl[sim.hip_act],sim.data.ctrl[sim.wheel_act]]))
        air+=sum(obs['contacts'].values())<1
        forces=max(forces,max(obs['contacts'].values(),default=0))
        if 23<=control.clock<25 and k%20==0:checks.append(solve(sim,facets=16)['feasible'])
        if control.clock>=40 or control.failure or obs['body_pos'][2]<.06:break
    return dict(case=case,clock=control.clock,failure=control.failure,pitch_roll=peak.tolist(),peaks=torque.tolist(),air=int(air),force=forces,static_feasible=sum(checks),static_samples=len(checks),heights=(sim.data.xpos[sim.wheel_body,2]-sim.r).tolist())

if __name__=='__main__':
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(trial,[(label,gain) for label in ['150_300','170_280'] for gain in [1,3]]):
            rows.append(row);print(json.dumps(row),flush=True)
    (Path(__file__).resolve().parents[1]/'results/A4_roll_search.json').write_text(json.dumps(rows,indent=2))
