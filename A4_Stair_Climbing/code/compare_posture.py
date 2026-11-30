"""Compare measured old/new attitudes and render matched physical keyframes."""
from pathlib import Path
import os
import tempfile
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'a4_matplotlib'))
import json
import numpy as np
import mujoco
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw
from stair_sequence import V2Sim

A4=Path(__file__).resolve().parents[1]
OUT=A4/'results'
fig,axes=plt.subplots(2,2,figsize=(13,7),sharex=True)
summary={}
canvas=Image.new('RGB',(1280,960),'white')
for column,label in enumerate(('150_300','170_280')):
    sim=V2Sim(terrain='stairs_'+label)
    summary[label]={}
    for version,folder,color in [('before',A4/'revision_before_posture','#b74b45'),('after',OUT,'#147d92')]:
        record=np.load(folder/f'A4_validated_{label}.npz')
        nq=int(record['nq']);rows=record['measurements'][::20]
        attitudes=[]
        for frame in record['frames']:
            sim.data.qpos[:]=frame[:nq]
            mujoco.mj_forward(sim.model,sim.data)
            rotation=sim.data.xmat[sim.torso].reshape(3,3)
            attitudes.append(np.degrees(np.arctan2(rotation[2,:2],-rotation[2,2])))
        attitudes=np.asarray(attitudes)
        summary[label][version]=dict(pitch_peak_deg=float(abs(attitudes[:,0]).max()),roll_peak_deg=float(abs(attitudes[:,1]).max()),pitch_rms_deg=float(np.sqrt(np.mean(attitudes[:,0]**2))),sampling_period_s=.04)
        for j in range(2):
            axes[j,column].plot(rows[:,0],attitudes[:,j],label=version,color=color,linewidth=1)
            axes[j,column].grid(alpha=.25)
        axes[0,column].set_title(label.replace('_',' / ')+' mm')
        index=int(np.argmin(abs(rows[:,1]-5)))
        sim.data.qpos[:]=record['frames'][index,:nq]
        mujoco.mj_forward(sim.model,sim.data)
        picture=Image.fromarray(sim.render(camera='iso',width=640,height=480))
        draw=ImageDraw.Draw(picture)
        draw.rectangle((0,0,640,40),fill='white')
        draw.text((12,12),f'{label} | {version} | phase 5 s | pitch {attitudes[index,0]:.2f} deg',fill='black')
        canvas.paste(picture,(column*640,(0 if version=='before' else 1)*480))
axes[0,0].set_ylabel('Body pitch from inverted level (deg)')
axes[1,0].set_ylabel('Body roll (deg)')
for axis in axes[1]:axis.set_xlabel('Physics time (s)')
for axis in axes[0]:axis.legend()
fig.suptitle('Measured posture comparison - identical robot and terrains')
fig.tight_layout();fig.savefig(OUT/'A4_posture_comparison.png',dpi=180)
canvas.save(OUT/'A4_posture_before_after.png')
(OUT/'A4_posture_comparison.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary),flush=True)
