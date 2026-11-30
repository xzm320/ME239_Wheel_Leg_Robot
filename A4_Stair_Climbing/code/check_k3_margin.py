"""Upper bound on projected longitudinal margin at the start of K3.

Assumes the README's horizontal inverted torso, one wheel on the upper tread,
and the second wheel just leaving the lower floor. The torso and upper wheel
are placed as far forward as the following riser permits, with zero clearance.
"""
from pathlib import Path
import json
import numpy as np
import mujoco
from stair_sequence import V2Sim

results={}
for label,h,tread in [('170_280',.17,.28)]:
    sim=V2Sim(terrain='stairs_'+label)
    sim.reset(pose='hang')
    p=sim.P['parameters'];r=sim.r
    nose=np.sqrt(r*r-(r-h)**2)
    hip=np.array([tread-p['body_length']/2,h+p['body_height']/2+.003])
    feet=[np.array([tread-nose,h+r]),np.array([-nose,r])]
    sim.data.qpos[:3]=[1+hip[0],0,hip[1]]
    for side,foot in enumerate(feet):
        qb,qc=sim.fb.ik(hip-foot)
        ra,rd,_=sim.fb.passive(qb,qc)
        sim.data.qpos[sim.hip_qadr[2*side:2*side+2]]=[qb,qc]
        suffix='L' if side==0 else 'R'
        sim.data.qpos[sim.pas_qadr['A_'+suffix]]=ra
        sim.data.qpos[sim.pas_qadr['D_'+suffix]]=rd
    mujoco.mj_forward(sim.model,sim.data)
    mass=sim.model.body_mass
    com=(mass[:,None]*sim.data.xipos).sum(axis=0)/mass.sum()
    bound=float(com[0]-1)
    results[label]=dict(max_forward_hip_x_from_nose_m=float(hip[0]),upper_wheel_x_from_nose_m=float(feet[0][0]),com_x_from_nose_m=bound,required_margin_m=.02,shortfall_m=.02-bound,assumption='horizontal inverted torso; lower-floor contact removed; remaining contact projections have x >= stair nose; zero front clearance')
out=Path(__file__).resolve().parents[1]/'results/A4_K3_geometry_bound.json'
out.write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
