"""Run three steps, pause on each level, and save measured verification data."""
from pathlib import Path
import argparse
import json
import numpy as np
import mujoco
from stair_sequence import StairSequence,V2Sim
from contact_qp import solve,contacts,support_margin


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--terrain',default='150_300',choices=['150_300','170_280'])
    args=parser.parse_args()
    h,tread=[int(x)/1000 for x in args.terrain.split('_')]
    sim=V2Sim(terrain='stairs_'+args.terrain)
    obs=sim.reset(pose='hang',x0=1-np.sqrt(sim.r**2-(sim.r-h)**2))
    control=StairSequence(h,tread,sim)
    out=Path(__file__).resolve().parents[1]/'results'
    records=[]; frames=[]; qp=[]; pauses=[]
    pause_start=None; paused_levels=set(); final_start=None
    worst_margin=np.inf; airborne=0; max_torque=np.zeros(6)
    for k in range(80000):
        phase=control.clock%40
        level=int(control.clock//40)+1
        if 38<=phase<39 and level not in paused_levels:
            control.pause(); pause_start=float(obs['t']); paused_levels.add(level)
            pauses.append(dict(level=level,start=pause_start,positions=[]))
        if control.paused:
            if k%20==0:
                pauses[-1]['positions'].append(obs['body_pos'].tolist())
            if obs['t']-pause_start>=5:
                control.resume(); pauses[-1]['end']=float(obs['t'])
        joints,wheels,done=control.step(obs)
        obs=sim.step(joints,wheels)
        actual=np.r_[sim.data.ctrl[sim.hip_act],sim.data.ctrl[sim.wheel_act]]
        max_torque=np.maximum(max_torque,abs(actual))
        rec=contacts(sim)
        margin=support_margin(sim,rec)
        worst_margin=min(worst_margin,margin)
        if sum(obs['contacts'].values())<1:
            airborne+=1
        records.append(np.r_[obs['t'],control.clock,actual,obs['body_pos'],margin,sim.data.xpos[sim.wheel_body].reshape(-1),[obs['contacts'].get(name,0) for name in ('tire_L','tire_R','lid_pad','body_box')]])
        if k%20==0:
            frames.append(np.r_[sim.data.qpos,sim.data.qvel])
        if k%20==0:
            result=solve(sim); result['t']=float(obs['t']); result['clock']=control.clock
            qp.append(result)
        if k%5000==0:
            print(args.terrain,round(obs['t'],2),round(control.clock,2),obs['body_pos'].tolist(),flush=True)
        if done:
            if final_start is None:
                final_start=obs['t']
            if obs['t']-final_start>=5:
                break
        if control.failure or abs(obs['body_pos'][1])>.3 or obs['body_pos'][2]<.06:
            break
    heights=sim.data.xpos[sim.wheel_body,2]-sim.r
    measurements=np.array(records)
    for pause in pauses:
        pause.pop('positions')
        positions=measurements[(measurements[:,0]>=pause['start'])&(measurements[:,0]<=pause.get('end',obs['t'])),8:11]
        pause['position_range_m']=np.ptp(positions,axis=0).tolist() if len(positions) else []
    summary=dict(terrain=args.terrain,three_steps=bool(np.all(abs(heights-3*h)<.01)),final_heights=heights.tolist(),failure=control.failure,duration=float(obs['t']),actuator_peaks=max_torque.tolist(),minimum_projected_margin_m=float(worst_margin),airborne_control_steps=airborne,qp_feasible=sum(r['feasible'] for r in qp),qp_samples=len(qp),pauses=pauses,gates=control.gate_events)
    np.savez_compressed(out/f'A4_validated_{args.terrain}.npz',measurements=measurements,frames=np.array(frames),nq=sim.model.nq)
    (out/f'A4_validated_{args.terrain}.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (out/f'A4_qp_{args.terrain}.json').write_text(json.dumps(qp,indent=2),encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    main()
