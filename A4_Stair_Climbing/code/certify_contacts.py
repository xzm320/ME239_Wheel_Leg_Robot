"""Higher-resolution friction-cone audit of every recorded video frame."""
from pathlib import Path
import argparse
import json
import numpy as np
import mujoco
from stair_sequence import V2Sim
from contact_qp import solve

parser=argparse.ArgumentParser()
parser.add_argument('--terrain',required=True,choices=['150_300','170_280'])
parser.add_argument('--retry-unresolved',action='store_true')
args=parser.parse_args()
out=Path(__file__).resolve().parents[1]/'results'
data=np.load(out/f'A4_validated_{args.terrain}.npz')
sim=V2Sim(terrain='stairs_'+args.terrain)
summary_path=out/f'A4_validated_{args.terrain}.json'
sim.model.opt.timestep=json.loads(summary_path.read_text()).get('physics_timestep_s',.00025)
nq=int(data['nq'])
results=json.loads((out/f'A4_qp_{args.terrain}.json').read_text()) if args.retry_unresolved else []
for index,frame in enumerate(data['frames']):
    if args.retry_unresolved and results[index]['feasible']:
        continue
    row=data['measurements'][min(index*20,len(data['measurements'])-1)]
    sim.data.qpos[:]=frame[:nq]
    sim.data.qvel[:]=frame[nq:]
    sim.data.ctrl[sim.hip_act]=row[2:6]
    sim.data.ctrl[sim.wheel_act]=row[6:8]
    mujoco.mj_forward(sim.model,sim.data)
    result=solve(sim,facets=16)
    result.update(t=float(row[0]),clock=float(row[1]))
    if args.retry_unresolved:
        results[index]=result
    else:
        results.append(result)
    if index%500==0:
        print(args.terrain,index,len(data['frames']),flush=True)
(out/f'A4_qp_{args.terrain}.json').write_text(json.dumps(results,indent=2))
path=out/f'A4_validated_{args.terrain}.json'
summary=json.loads(path.read_text())
summary.update(qp_feasible=sum(r['feasible'] for r in results),qp_samples=len(results),qp_friction_facets=16)
summary.setdefault('acceptance',{})['static_feasible_at_all_audited_samples']=all(r['feasible'] for r in results)
summary['qp_failure_status_counts']={status:sum(r['status']==status for r in results if not r['feasible']) for status in set(r['status'] for r in results if not r['feasible'])}
summary['qp_max_feasible_residual']=max((r['residual'] for r in results if r['feasible']),default=None)
path.write_text(json.dumps(summary,indent=2))
print(json.dumps(summary),flush=True)
