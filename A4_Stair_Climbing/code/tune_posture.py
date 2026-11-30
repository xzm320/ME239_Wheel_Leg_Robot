"""Compare attitude control settings in real, unconstrained MuJoCo dynamics."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from stair_sequence import StairSequence,V2Sim,initialize_stair_pose
from contact_qp import contacts,support_margin,solve

def trial(case):
    label,preload,gain,end,*offset=case
    h,t=[int(v)/1000 for v in label.split('_')]
    sim=V2Sim(terrain='stairs_'+label)
    bias=offset[3] if len(offset)>3 else .03
    obs=initialize_stair_pose(sim,h,bias)
    c=StairSequence(h,t,sim)
    c.preload=preload;c.pitch_gain=gain;c.support_end=end
    if offset:
        sim.model.opt.timestep=offset[0];sim.n_sub=round(sim.dt_ctrl/offset[0])
    if len(offset)>1:
        c.support_start=offset[1]
        c.gates=[(40*i+t,i,t) for i in range(3) for t in (15,23,32,37,40)]
    if len(offset)>2:
        c.smooth_support=bool(offset[2])
    if len(offset)>4:
        sim.support_lower_start=offset[4];sim.support_lower_duration=offset[5]
    peaks=np.zeros(6);tilt=np.zeros(2);phase_tilt=np.zeros(4);air=0;force=0;minimum=1;static=[]
    for k in range(42500):
        tj,tw,_=c.step(obs);obs=sim.step(tj,tw)
        peaks=np.maximum(peaks,abs(np.r_[sim.data.ctrl[sim.hip_act],sim.data.ctrl[sim.wheel_act]]))
        R=sim.data.xmat[sim.torso].reshape(3,3)
        angles=np.degrees(np.arctan2(R[2,:2],-R[2,2]))
        tilt=np.maximum(tilt,abs(angles))
        phase=min(int(c.clock//10),3);phase_tilt[phase]=max(phase_tilt[phase],abs(angles[0]))
        air+=sum(obs['contacts'].values())<1
        force=max(force,max(obs['contacts'].values(),default=0))
        if k%20==0:minimum=min(minimum,support_margin(sim,contacts(sim)))
        if 8<=c.clock<=15 and k%100==0:static.append(solve(sim,facets=16)['feasible'])
        if c.clock>=40 or c.failure or obs['body_pos'][2]<.06:break
    return dict(case=case,clock=c.clock,failure=c.failure,angles=tilt.tolist(),pitch_by_phase=phase_tilt.tolist(),peaks=peaks.tolist(),air=int(air),force=force,margin=minimum,heights=(sim.data.xpos[sim.wheel_body,2]-sim.r).tolist(),static_transfer_feasible=sum(static),static_transfer_samples=len(static))

if __name__=='__main__':
    cases=[(label,1,120,29,.0001,start,True,.03,8,2) for label in ['150_300','170_280'] for start in [9.5,10]]
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for result in pool.map(trial,cases):
            rows.append(result);print(json.dumps(result),flush=True)
    (Path(__file__).resolve().parents[1]/'results/A4_early_support_search.json').write_text(json.dumps(rows,indent=2))
