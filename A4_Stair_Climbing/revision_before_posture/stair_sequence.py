"""Contact-gated torque controller with pause and resume support."""
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'00_Shared'))
from v2sim import V2Sim
from planner import reference
from contact_qp import solve


class StairSequence:
    def __init__(self, riser, tread, sim=None):
        if not any(np.allclose([riser,tread],pair,atol=1e-9,rtol=0) for pair in ((.15,.30),(.17,.28))):
            raise ValueError('Validated stair sizes are 150/300 mm and 170/280 mm.')
        expected_terrain=f'stairs_{round(riser*1000)}_{round(tread*1000)}'
        if sim is not None and sim.terrain != expected_terrain:
            raise ValueError('Controller dimensions do not match the simulation terrain.')
        self.riser,self.tread=riser,tread
        self.sim=sim or V2Sim(terrain=expected_terrain)
        # Resolve wheel/edge contact chatter without changing geometry or friction.
        self.sim.model.opt.timestep=.00025
        self.sim.n_sub=round(self.sim.dt_ctrl/.00025)
        self.clock=0.0
        self.paused=False
        self.blocked_seconds=0.0
        self.failure=None
        self.gate_events=[]
        self.next_gate=0
        self.qp_next=0.0
        self.qp_torque=None
        self.qp_feedforward_updates=0
        self.joint_damping=12.0
        self.wheel_damping=12.0
        self.gates=[(40*i+t,i,t) for i in range(3) for t in (16,23,32,37,40)]

    def pause(self):
        self.paused=True

    def resume(self):
        self.paused=False

    def gate_ready(self, obs, level, phase):
        forces=obs['contacts']
        if phase==16:
            return forces.get('lid_pad',0)+forces.get('body_box',0)>5
        wheels=self.sim.data.xpos[self.sim.wheel_body]
        target=(level+1)*self.riser+self.sim.r
        if phase==23:
            return wheels[0,2]>target-.01 and forces.get('tire_L',0)>5
        return bool(np.all(wheels[:,2]>target-.01) and forces.get('tire_L',0)>5 and forces.get('tire_R',0)>5)

    def step(self, obs):
        sim=self.sim
        if not self.paused and self.clock<120:
            proposed=min(120,self.clock+sim.dt_ctrl)
            if self.next_gate<len(self.gates):
                gate,level,phase=self.gates[self.next_gate]
                if proposed>=gate:
                    if self.gate_ready(obs,level,phase):
                        self.gate_events.append(dict(t=float(obs['t']),level=level+1,phase=phase,wait=self.blocked_seconds))
                        self.blocked_seconds=0.0
                        self.next_gate+=1
                    else:
                        proposed=gate-1e-7
                        self.blocked_seconds+=sim.dt_ctrl
                        if self.blocked_seconds>5:
                            self.failure=f'contact gate timeout at level {level+1}, phase {phase}'
            self.clock=proposed
        q,_=reference(sim,self.clock,self.riser,self.tread)
        def potential(q4):
            com,axle=sim.fb.pend_com(q4)
            return sim.fb.m_pend*9.81*(axle[1]-com[1])
        ff=np.zeros(4)
        for j in range(4):
            dq=np.zeros(4); dq[j]=1e-5
            ff[j]=(potential(q+dq)-potential(q-dq))/2e-5
        joints=np.clip(500*(q-obs['joint_q'])-self.joint_damping*obs['joint_qd']+ff,-18,18)
        com,axle=sim.fb.pend_com(q)
        error=(np.pi-sim.body_pitch(obs['body_quat'])+np.pi)%(2*np.pi)-np.pi
        phase=min(self.clock,119.999)%40
        feedforward=sim.fb.m_pend*9.81*(axle[0]-com[0])/2
        if 5<=phase<=11:
            if obs['t']>=self.qp_next:
                result=solve(sim)
                self.qp_torque=np.mean(result['torque'][4:]) if result['feasible'] else None
                self.qp_next=obs['t']+.2
                self.qp_feedforward_updates+=int(result['feasible'])
            if self.qp_torque is not None:
                feedforward=.9*feedforward+.1*self.qp_torque
        torque=np.clip(feedforward+120*error+self.wheel_damping*obs['imu_gyro'][1],-22,22)
        if phase<15 or phase>37:
            torque=max(torque,1)
        if 15<=phase<=33:
            torque=6.0
        wheel_torque=np.array([torque,torque])
        if self.riser>.16:
            if 15<=phase<23:
                wheel_torque[:]=[4.0,8.0]
            elif 23<=phase<=30:
                wheel_torque[:]=[8.0,4.0]
        return joints,wheel_torque,self.clock>=120
