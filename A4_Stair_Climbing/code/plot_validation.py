"""Create engineering plots from full-rate measured data and QP results."""
from pathlib import Path
import os
import tempfile
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'a4_matplotlib'))
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parents[1]/'results'
for label in ('150_300','170_280'):
    data=np.load(OUT/f'A4_validated_{label}.npz')['measurements']
    qp=json.loads((OUT/f'A4_qp_{label}.json').read_text())
    t=data[:,0]
    fig,axs=plt.subplots(6,1,figsize=(12,17),sharex=True)
    axs[0].plot(t,data[:,14]-.3,label='Left wheel')
    axs[0].plot(t,data[:,17]-.3,label='Right wheel')
    axs[0].set_ylabel('Wheel bottom (m)')
    axs[1].plot(t,data[:,2:6]); axs[1].axhline(18,color='r',linestyle='--');axs[1].axhline(-18,color='r',linestyle='--')
    axs[1].set_ylabel('Applied hip torque (Nm)')
    axs[1].legend(['L_B','L_C','R_B','R_C'],ncol=4)
    axs[2].plot(t,data[:,6:8]);axs[2].axhline(22,color='r',linestyle='--');axs[2].axhline(-22,color='r',linestyle='--')
    axs[2].set_ylabel('Applied wheel torque (Nm)')
    axs[2].legend(['Left wheel','Right wheel'])
    axs[3].plot(t,100*data[:,11]);axs[3].axhline(2,color='r',linestyle='--',label='README threshold')
    axs[3].set_ylabel('Projected margin (cm)')
    qt=[r['t'] for r in qp]; qforces=[sum(f[0] for f in r.get('forces',[])) if r['feasible'] else np.nan for r in qp]
    if data.shape[1]>=22:
        for j,name in enumerate(['Left tire','Right tire','Lid pad','Body box']):
            axs[4].plot(t,data[:,18+j],label=name)
    else:
        axs[4].plot(qt,qforces,label='QP total normal force (feasible samples)')
    axs[4].set_ylabel('Contact normal force (N)');axs[4].set_xlabel('Time (s)')
    if data.shape[1]>=25:
        axs[5].plot(t,data[:,22],label='Pitch')
        axs[5].plot(t,data[:,23],label='Roll')
        axs[5].set_ylabel('Body attitude (deg)');axs[5].set_xlabel('Time (s)');axs[5].legend()
    for ax in axs:
        ax.grid(alpha=.3)
    axs[0].legend();axs[3].legend();axs[4].legend()
    fig.suptitle(f'Stair validation {label.replace("_"," / ")} mm')
    fig.tight_layout();fig.savefig(OUT/f'A4_validation_{label}.png',dpi=170);plt.close(fig)

fig,ax=plt.subplots(figsize=(9,5))
positions=np.arange(2)
for shift,label in [(-.18,'150_300'),(.18,'170_280')]:
    data=np.load(OUT/f'A4_validated_{label}.npz')['measurements']
    phase=data[:,1]%40
    values=[float(np.max(np.sum(abs(data[(phase>=5)&(phase<9.5),6:8]),axis=1))),float(np.max(np.sum(abs(data[(phase>=10)&(phase<=29),6:8]),axis=1)))]
    ax.bar(positions+shift,values,width=.35,label=label.replace('_',' / '))
ax.set_xticks(positions,['A: unsupported body transfer','B: body supported on tread'])
ax.set_ylabel('Measured total wheel torque peak (Nm)')
fig.text(.5,.025,'C: dynamic swing not selected; implemented sequence uses A + B',ha='center',fontsize=9)
ax.legend();ax.grid(axis='y',alpha=.3);fig.tight_layout(rect=(0,.06,1,1));fig.savefig(OUT/'A4_strategy_comparison.png',dpi=170)
