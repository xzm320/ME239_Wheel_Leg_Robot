"""Run three steps, pause on each level, and save measured verification data."""
from pathlib import Path
import argparse
import json
import numpy as np
import mujoco
from stair_sequence import StairSequence,V2Sim,initialize_stair_pose
from contact_qp import solve,contacts,support_margin


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--terrain',default='150_300',choices=['150_300','170_280'])
    args=parser.parse_args()
    h,tread=[int(x)/1000 for x in args.terrain.split('_')]
    sim=V2Sim(terrain='stairs_'+args.terrain)
    obs=initialize_stair_pose(sim,h)
    control=StairSequence(h,tread,sim)
    out=Path(__file__).resolve().parents[1]/'results'
    records=[]; frames=[]; qp=[]; pauses=[]
    pause_start=None; paused_levels=set(); final_start=None
    worst_margin=np.inf; airborne=0; max_torque=np.zeros(6)
    peak_attitude=np.zeros(2);peak_contact_force=0.0;peak_angular_speed=0.0;non_inverted=0;peak_yaw=0.0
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
        rotation=sim.data.xmat[sim.torso].reshape(3,3)
        non_inverted+=rotation[2,2]>=0
        pitch_roll=np.degrees(np.arctan2(rotation[2,:2],-rotation[2,2]))
        peak_attitude=np.maximum(peak_attitude,abs(pitch_roll))
        peak_contact_force=max(peak_contact_force,max(obs['contacts'].values(),default=0))
        angular_speed=float(np.linalg.norm(obs['imu_gyro']))
        peak_angular_speed=max(peak_angular_speed,angular_speed)
        yaw=float(np.degrees(sim.body_yaw(obs['body_quat'])))
        peak_yaw=max(peak_yaw,abs(yaw))
        records.append(np.r_[obs['t'],control.clock,actual,obs['body_pos'],margin,sim.data.xpos[sim.wheel_body].reshape(-1),[obs['contacts'].get(name,0) for name in ('tire_L','tire_R','lid_pad','body_box')],pitch_roll,angular_speed,yaw])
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
    summary.update(peak_pitch_deg=float(peak_attitude[0]),peak_roll_deg=float(peak_attitude[1]),peak_yaw_deg=peak_yaw,peak_angular_speed_rad_s=peak_angular_speed,peak_contact_force_N=peak_contact_force,physics_timestep_s=sim.model.opt.timestep)
    summary['acceptance']={
        'three_steps':summary['three_steps'] and control.clock>=120 and not control.failure,
        'always_inverted':not non_inverted,
        'continuous_effective_contact':airborne==0,
        'actuator_limits':bool(np.all(max_torque<=np.array([18]*4+[22]*2)+1e-8)),
        'pause_on_each_level':len(pauses)==3 and all(p.get('end',0)-p['start']>=5 for p in pauses),
        'projected_margin_20mm':bool(worst_margin>=.02),
        'static_feasible_at_all_audited_samples':all(r['feasible'] for r in qp)}
    np.savez_compressed(out/f'A4_validated_{args.terrain}.npz',measurements=measurements,frames=np.array(frames),nq=sim.model.nq)
    (out/f'A4_validated_{args.terrain}.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (out/f'A4_qp_{args.terrain}.json').write_text(json.dumps(qp,indent=2),encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    main()
