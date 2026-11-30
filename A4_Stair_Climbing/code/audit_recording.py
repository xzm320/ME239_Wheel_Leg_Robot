"""Independent kinematic audit of saved states."""
from pathlib import Path
import json
import numpy as np
import mujoco
from stair_sequence import V2Sim

OUT=Path(__file__).resolve().parents[1]/'results'
results={}
for label in ('150_300','170_280'):
    data=np.load(OUT/f'A4_validated_{label}.npz')
    nq=int(data['nq'])
    sim=V2Sim(terrain='stairs_'+label)
    closure=0.0; max_up=-1.0; penetration=0.0;unexpected={}
    for frame in data['frames']:
        sim.data.qpos[:]=frame[:nq]
        sim.data.qvel[:]=frame[nq:]
        mujoco.mj_forward(sim.model,sim.data)
        # Link sites occupy different lateral layers. Audit the actual connect anchors.
        equality_rows=np.asarray(sim.data.efc_type)==int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
        residual=np.asarray(sim.data.efc_pos)[equality_rows].reshape(-1,3)
        closure=max(closure,float(np.max(np.linalg.norm(residual,axis=1))))
        max_up=max(max_up,float(sim.data.xmat[sim.torso].reshape(3,3)[2,2]))
        penetration=max(penetration,max((-float(c.dist) for c in sim.data.contact),default=0))
        for contact in sim.data.contact:
            ids=[int(contact.geom1),int(contact.geom2)]
            robot=[g for g in ids if sim.model.geom_bodyid[g]!=0]
            if len(robot)!=1 or contact.dist>=0:continue
            name=mujoco.mj_id2name(sim.model,mujoco.mjtObj.mjOBJ_GEOM,robot[0]) or f'geom{robot[0]}'
            if name not in ('tire_L','tire_R','lid_pad','body_box'):
                entry=unexpected.setdefault(name,dict(contact_samples=0,max_penetration_m=0.0))
                entry['contact_samples']+=1
                entry['max_penetration_m']=max(entry['max_penetration_m'],-float(contact.dist))
    results[label]=dict(frames=len(data['frames']),body_inverted_at_every_recorded_frame=max_up<0,max_body_up_z=max_up,max_loop_closure_error_m=closure,max_contact_penetration_m=penetration,unintended_link_contacts=unexpected)
    summary_path=OUT/f'A4_validated_{label}.json'
    summary=json.loads(summary_path.read_text())
    measured=data['measurements']
    for pause in summary['pauses']:
        positions=measured[(measured[:,0]>=pause['start'])&(measured[:,0]<=pause.get('end',measured[-1,0])),8:11]
        pause['position_range_m']=np.ptp(positions,axis=0).tolist()
    summary_path.write_text(json.dumps(summary,indent=2))
(OUT/'A4_recording_audit.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
