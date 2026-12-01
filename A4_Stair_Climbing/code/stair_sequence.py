"""Contact-gated torque controller with pause and resume support."""
import numpy as np
import mujoco
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'00_Shared'))
from v2sim import V2Sim
from planner import reference,smooth
from contact_qp import solve


def initialize_stair_pose(sim,riser,hip_bias=.03):
    """Place the initial, closed-chain K0 pose with a forward torso bias.

    Called once before physics starts. No states are prescribed during motion.
    The bias supplies a horizontal lever arm for forward edge preload at level attitude.
    """
    sim.stair_hip_bias=hip_bias
    sim.reset(pose='hang',x0=1-np.sqrt(sim.r**2-(sim.r-riser)**2))
    q=sim.fb.ik([hip_bias,-sim.P['parameters']['d_hang']])
    ra,rd,_=sim.fb.passive(*q)
    sim.data.qpos[0]+=hip_bias
    for side,suffix in enumerate(('L','R')):
        sim.data.qpos[sim.hip_qadr[2*side:2*side+2]]=q
        sim.data.qpos[sim.pas_qadr['A_'+suffix]]=ra
        sim.data.qpos[sim.pas_qadr['D_'+suffix]]=rd
    mujoco.mj_forward(sim.model,sim.data)
    return sim.observe()


class StairSequence:
    """Force-driven stair controller.

    With no supplied simulator, initialize the new K0 automatically. Call
    initialize_stair_pose(sim, riser) before supplying a fresh simulator;
    existing simulators are never teleported by this constructor or step().
    Pause freezes reference progress while step() continues producing torques.
    """
    # (phase start, phase end, clock rate) inside the 40 s reference cycle. Rate 1 is the
    # original timing; the fast schedules run the reference faster, most of all where the
    # original cycle only waits for contact forces to settle.
    SCHEDULES = {
        'original': [(0, 40, 1.0)],
        'fast_together': [(0, 5, 2.0), (5, 10, 1.5), (10, 15, 2.5), (15, 21, 1.5), (21, 30, 4.0),
                          (30, 33, 1.5), (33, 37, 1.5), (37, 40, 3.0)],
        'fast_sequential': [(0, 5, 2.0), (5, 10, 1.5), (10, 15, 2.5), (15, 21, 1.5), (21, 23, 3.0),
                            (23, 29, 1.5), (29, 30, 3.0), (30, 33, 1.5), (33, 37, 1.5), (37, 40, 3.0)],
    }

    def __init__(self, riser, tread, sim=None, lift='sequential', yaw_hold=True, schedule='fast_sequential',
                 top_landing=False, top_offset=None):
        if not any(np.allclose([riser,tread],pair,atol=1e-9,rtol=0) for pair in ((.15,.30),(.17,.28))):
            raise ValueError('Validated stair sizes are 150/300 mm and 170/280 mm.')
        expected_terrain=f'stairs_{round(riser*1000)}_{round(tread*1000)}'
        if sim is not None and sim.terrain != expected_terrain:
            raise ValueError('Controller dimensions do not match the simulation terrain.')
        if lift not in ('sequential','together'):
            raise ValueError("lift must be 'sequential' or 'together'")
        self.riser,self.tread=riser,tread
        self.sim=sim or V2Sim(terrain=expected_terrain)
        self.lift=lift
        self.sim.stair_lift_together=lift=='together'
        self.yaw_hold=yaw_hold
        self.schedule=self.SCHEDULES[schedule] if isinstance(schedule,str) else list(schedule)
        self.yaw_gain,self.yaw_rate_gain,self.yaw_limit=3.0,0.5,2.0
        # Rise onto a top landing: no next riser stops the first tyre that arrives up there, so a
        # position hold on that tyre stands in for the missing riser while the other tyre lifts.
        self.top_landing=top_landing
        self.hold_gain,self.hold_damping=400.0,40.0   # N*m per m, N*m per m/s
        self.top_offset=(0.06 if top_offset is None else top_offset) if top_landing else 0.0  # m past the nose
        self.sim.stair_top_offset=self.top_offset
        self.hold_angle=[None,None]
        if sim is None:
            initialize_stair_pose(self.sim,riser)
        # Resolve wheel/edge contact chatter without changing geometry or friction.
        self.sim.model.opt.timestep=.0001
        self.sim.n_sub=round(self.sim.dt_ctrl/.0001)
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
        self.pitch_gain=120.0
        self.preload=1.0
        self.support_end=29.0
        self.support_start=9.5
        self.smooth_support=True
        self.roll_gain=1.0
        self.gates=[(40*i+t,i,t) for i in range(3) for t in (15,23,32,37,40)]
        self.yaw_ref=self.heading()

    def heading(self):
        """World yaw of the torso's long axis; valid upright or inverted."""
        rotation=self.sim.data.xmat[self.sim.torso].reshape(3,3)
        return float(np.arctan2(rotation[1,0],rotation[0,0]))

    def rate(self, phase):
        for start,end,value in self.schedule:
            if start<=phase<end:
                return value
        return 1.0

    def pause(self):
        self.paused=True

    def resume(self):
        self.paused=False

    def gate_ready(self, obs, level, phase):
        forces=obs['contacts']
        if phase==15:
            return forces.get('lid_pad',0)+forces.get('body_box',0)>5
        wheels=self.sim.data.xpos[self.sim.wheel_body]
        target=(level+1)*self.riser+self.sim.r
        if phase==23:
            return wheels[0,2]>target-.01 and forces.get('tire_L',0)>5
        return bool(np.all(wheels[:,2]>target-.01) and forces.get('tire_L',0)>5 and forces.get('tire_R',0)>5)

    def step(self, obs):
        sim=self.sim
        if not self.paused and self.clock<120:
            proposed=min(120,self.clock+sim.dt_ctrl*self.rate(self.clock%40))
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
        if self.roll_gain:
            rotation=sim.data.xmat[sim.torso].reshape(3,3)
            roll=np.arctan2(rotation[2,1],-rotation[2,2])
            phase=min(self.clock,119.999)%40
            weight=smooth(phase,14.5,.5)*(1-smooth(phase,29,.5))
            correction=np.clip(self.roll_gain*sim.P['parameters']['track']/2*roll,-.008,.008)*weight
            for side,sign in ((0,-1),(1,1)):
                offset=sim.fb.points(*q[side*2:side*2+2])[2].copy()
                offset[1]+=sign*correction
                q[side*2:side*2+2]=sim.fb.ik(offset)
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
        torque=np.clip(feedforward+self.pitch_gain*error+self.wheel_damping*obs['imu_gyro'][1],-22,22)
        if phase<15 or phase>37:
            torque=max(torque,self.preload)
        if self.support_start<=phase<=self.support_end:
            torque=6.0
        wheel_torque=np.array([torque,torque])
        if self.riser>.16 and self.lift=='sequential':
            if 15<=phase<23:
                wheel_torque[:]=[4.0,8.0]
            elif 23<=phase<=min(30,self.support_end):
                wheel_torque[:]=[8.0,4.0]
        if self.smooth_support:
            balance_torque=np.clip(feedforward+self.pitch_gain*error+self.wheel_damping*obs['imu_gyro'][1],-22,22)
            if phase<15 or phase>37:
                balance_torque=max(balance_torque,self.preload)
            support_weight=smooth(phase,self.support_start,.5)*(1-smooth(phase,self.support_end,.5))
            desired_support=np.full(2,6.0)
            if self.riser>.16 and self.lift=='sequential':
                asymmetry=smooth(phase,15,.5)-2*smooth(phase,23,.5)
                desired_support+=np.array([-2.,2.])*asymmetry
            wheel_torque=(1-support_weight)*balance_torque+support_weight*desired_support
        if self.top_landing and self.lift=='sequential' and phase<33:
            # Virtual riser on a top landing. On a normal step the next riser stops each tyre that
            # has come up; on a landing nothing does, so every tyre that is up (left from 23 s, right
            # from 27.5 s of the cycle) gets stiff feedback on how far it has rolled since it
            # arrived, on top of A4's own torque. The reference follows the planned 30-33 s shift.
            # At 33 s both tyres are on the landing; the caller hands over to A3's hanging controller
            # there (A4's own 33-37 s lowering relies on a riser to push against).
            # Rolled distance uses sensors only: r*(encoder - body pitch - AO angle) (V2Sim.wip_state).
            wrap=lambda a:(a+np.pi)%(2*np.pi)-np.pi
            thb=sim.body_pitch(obs['imu_quat'])
            shift=(self.tread-np.sqrt(sim.r**2-(sim.r-self.riser)**2))*smooth(phase,30,3)
            wheel_torque=np.asarray(wheel_torque,float).copy()
            for side,arrive in ((0,23.0),(1,27.5)):
                if phase<arrive:
                    continue
                phi=sim.fb.passive(obs['joint_q'][2*side],obs['joint_q'][2*side+1])[2]
                if self.hold_angle[side] is None:
                    self.hold_angle[side]=(float(obs['wheel_q'][side]),thb,phi)
                gamma0,thb0,phi0=self.hold_angle[side]
                rolled=sim.r*((obs['wheel_q'][side]-gamma0)-wrap(thb-thb0)-wrap(phi-phi0))
                speed=sim.r*(obs['wheel_qd'][side]+obs['imu_gyro'][1])
                # the right tyre is still being placed past the nose (planner) when its hold starts
                target=shift+(self.top_offset*smooth(phase,28,1.5) if side==1 else 0.0)
                wheel_torque[side]=np.clip(wheel_torque[side]-self.hold_gain*(rolled-target)
                                           -self.hold_damping*speed,-22,22)
        if self.yaw_hold:
            rotation=sim.data.xmat[sim.torso].reshape(3,3)
            yaw_rate=float((rotation@obs['imu_gyro'])[2])
            error=(self.heading()-self.yaw_ref+np.pi)%(2*np.pi)-np.pi
            wheel_torque=np.asarray(wheel_torque,float).copy()
            if phase<15 or phase>=30:
                # Heading hold with differential wheel torque while both tyres are on a tread.
                differential=float(np.clip(-self.yaw_gain*error-self.yaw_rate_gain*yaw_rate,-self.yaw_limit,self.yaw_limit))
                wheel_torque=np.clip(wheel_torque+[-differential,differential],-22,22)
        return joints,wheel_torque,self.clock>=120
