"""Generate presentation figures and an evidence-based acceptance summary."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from controllers import wrap
from experiments import OUT

plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
                     'figure.dpi':140, 'savefig.bbox':'tight'})


def read(name):
    with (OUT/name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def col(rows, key):
    return np.array([float(r[key]) for r in rows])


def save(fig, name):
    fig.savefig(OUT/f'A3_{name}.png'); plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[2]
    params = json.loads((root/'00_Shared/Robot_Parameters_V2.json').read_text(encoding='utf-8'))
    gains = json.loads((OUT/'A3_gains.json').read_text())['compact']
    traces = {m:read(f'A3_{m}_trace.csv') for m in ('energy_1','trajectory_1')}
    fig, ax = plt.subplots(1,2,figsize=(11,4))
    w=params['wip']; p=w['poses']['compact']; J=p['Ip']+w['m_p']*p['d']**2
    for name, rows in traces.items():
        t=col(rows,'t'); th=col(rows,'theta'); om=col(rows,'omega')
        E=.5*J*om**2+w['m_p']*9.81*p['d']*(np.cos(th)-1)
        ax[0].plot(t,E,label=name)
        ax[1].plot(np.rad2deg(th),om,label=name)
    ax[0].axhline(0,color='gray',ls=':'); ax[0].set(xlabel='Time (s)',ylabel='Pendulum diagnostic energy (J)',xlim=(0,3))
    ax[1].set(xlabel='Pendulum angle (deg)',ylabel='Angular speed (rad/s)')
    for a in ax: a.legend(); a.grid(alpha=.2)
    save(fig,'energy_phase')

    fig, ax=plt.subplots(figsize=(7,5))
    P=np.array(gains['P']); c=gains['c']; S=P[np.ix_([1,3],[1,3])]
    z=np.array([np.cos(np.linspace(0,2*np.pi,300)),np.sin(np.linspace(0,2*np.pi,300))])
    ellipse=np.linalg.solve(np.linalg.cholesky(S).T,z)*np.sqrt(c)
    ax.plot(np.rad2deg(ellipse[0]),ellipse[1],color='#275dad',label='V < c slice, x=v=0')
    if (OUT/'A3_basin.csv').exists():
        basin=read('A3_basin.csv')
        for success, color in [('True','#42a56b'),('False','#d87171')]:
            r=[r for r in basin if r['converged']==success]
            ax.scatter(np.rad2deg(col(r,'theta')),col(r,'omega'),c=color,s=35,label=f'Full model converged: {success}')
    for name, rows in traces.items():
        ax.plot(np.rad2deg(col(rows,'theta')),col(rows,'omega'),lw=1,label=name)
    ax.set(xlim=(-50,50),ylim=(-5,5),xlabel='Angle (deg)',ylabel='Angular speed (rad/s)',
           title='Empirical attraction slice and actuator-bound ellipse')
    ax.legend(fontsize=8,loc='upper left',bbox_to_anchor=(1.01,1)); ax.grid(alpha=.2); save(fig,'attraction_region')

    fig, ax=plt.subplots(3,1,figsize=(10,8),sharex=True)
    rows=traces['trajectory_1']; t=col(rows,'t')
    for key in ('hip_L_B','hip_L_C','hip_R_B','hip_R_C'):
        ax[0].plot(t,col(rows,key),label=key)
    ax[0].axhline(18,color='red',ls='--'); ax[0].axhline(-18,color='red',ls='--')
    ax[0].set(ylabel='Hip torque (Nm)'); ax[0].legend(ncol=4,fontsize=8)
    ax[1].plot(t,col(rows,'wheel_L')+col(rows,'wheel_R')); ax[1].set(ylabel='Total wheel torque (Nm)')
    ax[2].plot(t,col(rows,'x_truth'),label='Measured axle x'); ax[2].plot(t,col(rows,'v'),label='Estimated velocity')
    ax[2].legend(); ax[2].set(xlabel='Time (s)',ylabel='m / m/s')
    for a in ax:a.grid(alpha=.2)
    save(fig,'torques_braking')

    comparison=read('A3_comparison.csv'); labels=[('Energy' if r['method']=='energy' else f'T={r["duration"]} s') for r in comparison]
    fig,ax=plt.subplots(1,3,figsize=(13,4))
    for a,key,title,limit in zip(ax,['capture_s','hip_peak_Nm','travel_m'],['Capture time (s)','Peak hip torque (Nm)','Axle range incl. braking (m)'],[2,18,1]):
        a.bar(labels,col(comparison,key),color=['#e89d45']+['#5085ba']*5)
        a.axhline(limit,color='red',ls='--'); a.set_title(title); a.tick_params(axis='x',rotation=45)
    save(fig,'strategy_comparison')

    fig, ax=plt.subplots(figsize=(12,4)); ax.set(xlim=(0,12),ylim=(0,4)); ax.axis('off')
    states=[('Upright',.2,2.5),('Retract',2.5,2.5),('Lower',4.8,2.5),('Hang / drive',7.1,2.5),
            ('Prepare',9.4,2.5),('Swing',9.4,.6),('Catch / brake',6.4,.6),('Extend',3.4,.6)]
    for label,x,y in states:
        ax.add_patch(FancyBboxPatch((x,y),1.8,.6,boxstyle='round,pad=.08',facecolor='#e4edf7',edgecolor='#35618b'))
        ax.text(x+.9,y+.3,label,ha='center',va='center')
    for i,j in [(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7),(7,0)]:
        _,x,y=states[i]; _,xx,yy=states[j]
        ax.add_patch(FancyArrowPatch((x+.9,y+.3),(xx+.9,yy+.3),arrowstyle='-|>',mutation_scale=15,
                                    shrinkA=55,shrinkB=55,color='#35618b'))
    ax.text(.1,.1,'Guards, dwell times and fault behavior: see A3 README. Catch guard: moving-reference e^T P e < 0.65 c.',fontsize=9)
    save(fig,'state_machine')

    demos=read('A3_demos.csv') if (OUT/'A3_demos.csv').exists() else []
    if demos:
        fig,ax=plt.subplots(1,2,figsize=(11,4))
        for name,a in [('lower',ax[0]),('drive',ax[1])]:
            rows=read(f'A3_{name}_trace.csv'); t=col(rows,'t')
            a.plot(t,np.rad2deg(wrap(col(rows,'theta')-np.pi)),label='Hanging angle error (deg)')
            a.plot(t,col(rows,'v'),label='Speed (m/s)'); a.set(xlabel='Time (s)',title=name); a.grid(alpha=.2); a.legend()
        save(fig,'lower_hanging_drive')

    summary={}
    fig,ax=plt.subplots(1,3,figsize=(12,4))
    for method,filename in [('trajectory','A3_monte_carlo.csv'),('energy','A3_monte_carlo_energy.csv')]:
        if not (OUT/filename).exists(): continue
        mc=read(filename); passed=sum(r['acceptance']=='True' for r in mc)
        success=sum(r['success']=='True' for r in mc)
        summary[method]=dict(trials=len(mc),stabilized=success,accepted=passed,
                              acceptance_rate=passed/len(mc),max_hip_Nm=max(col(mc,'hip_peak_Nm')),
                              max_travel_m=max(col(mc,'travel_m')),max_capture_s=max(col(mc,'capture_s')))
        for a,key in zip(ax,['capture_s','hip_peak_Nm','travel_m']):
            a.hist(col(mc,key),bins=12,alpha=.55,label=method); a.set_title(key); a.legend()
    save(fig,'monte_carlo')
    (OUT/'A3_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
