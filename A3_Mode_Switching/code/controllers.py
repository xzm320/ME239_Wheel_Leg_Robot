"""A3 controllers; all physical parameters come from the shared JSON via V2Sim."""
from __future__ import annotations

import sys
from enum import Enum
from pathlib import Path

import mujoco
import numpy as np
from scipy.linalg import solve_continuous_are

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '00_Shared'))
from v2sim import V2Sim


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def quintic(t, duration, start, end):
    if duration <= 0:
        raise ValueError('duration must be positive')
    z = np.clip(t / duration, 0, 1)
    h = 10*z**3 - 15*z**4 + 6*z**5
    hd = (30*z**2 - 60*z**3 + 30*z**4) / duration
    hdd = (60*z - 180*z**2 + 120*z**3) / duration**2
    delta = np.asarray(end) - np.asarray(start)
    return np.asarray(start)+delta*h, delta*hd, delta*hdd


class BalanceController:
    """Local A2 fallback. Replace with A2's K/P and callback when available."""
    def __init__(self, sim, pose='compact', hanging=False):
        self.sim, self.pose, self.hanging = sim, pose, hanging
        w = sim.P['wip']; p = w['poses'][pose]
        mp, r, d = w['m_p'], w['r'], p['d']
        a = w['m_w'] + w['I_w']/r**2 + mp
        J = p['Ip'] + mp*d*d
        sign = -1 if hanging else 1
        M = np.array([[a, sign*mp*d], [sign*mp*d, J]])
        A = np.zeros((4, 4)); A[0, 2] = A[1, 3] = 1
        A[2:, 1] = np.linalg.solve(M, [0, sign*mp*abs(sim.model.opt.gravity[2])*d])
        B = np.zeros((4, 1)); B[2:, 0] = np.linalg.solve(M, [1/r, -1])
        weights = [4, 400, 20, 40] if hanging else [2, 200, 8, 5]
        self.P = solve_continuous_are(A, B, np.diag(weights), [[1]])
        self.K = (B.T @ self.P).ravel()
        self.limit = 2*sim.env_wheel[3]
        self.c = float(self.limit**2 / (self.K @ np.linalg.solve(self.P, self.K)))
        self.A, self.B = A, B

    def error(self, s, ref):
        e = np.asarray(s)-np.asarray(ref)
        e[1] = wrap(e[1])
        return e

    def value(self, s, ref):
        e = self.error(s, ref)
        return float(e @ self.P @ e)

    def __call__(self, s, ref):
        return float(np.clip(-self.K @ self.error(s, ref), -self.limit, self.limit))


class FullModelInverse:
    """Local inverse dynamics using MuJoCo's closed-chain/contact forward solve.

    Three symmetric actuator channels -> two hip accelerations and pitch
    acceleration. Finite differences include AO motor reaction, armature,
    gravity, velocity forces and current contacts. No pinned axle or welded legs.
    A separate MjData prevents changing the actual integration state.
    """
    def __init__(self, sim):
        self.sim = sim
        self.scratch = mujoco.MjData(sim.model)
        self.previous = np.zeros(3)

    def solve(self, obs, qref, qdref=None, qddref=None, pitch_acc=None, wheel=None):
        sim, d = self.sim, self.scratch
        mujoco.mj_copyData(d, sim.model, sim.data)
        qdref = np.zeros(4) if qdref is None else qdref
        qddref = np.zeros(4) if qddref is None else qddref
        target = qddref + 700*(qref-obs['joint_q']) + 40*(qdref-obs['joint_qd'])
        target = np.array([target[[0, 2]].mean(), target[[1, 3]].mean(), pitch_acc or 0.0])

        def acceleration(u, full=False):
            d.ctrl[sim.hip_act] = [u[0], u[1], u[0], u[1]]
            d.ctrl[sim.wheel_act] = u[2]/2
            if full:
                mujoco.mj_forward(sim.model, d)
            else:
                # Only ctrl changes: reuse positions, contact Jacobians and
                # velocity forces, but recompute actuation and constraints.
                mujoco.mj_forwardSkip(sim.model, d, mujoco.mjtStage.mjSTAGE_VEL, 1)
            return np.array([d.qacc[sim.hip_dadr[[0, 2]]].mean(),
                             d.qacc[sim.hip_dadr[[1, 3]]].mean(), d.qacc[4]])

        u0 = self.previous.copy()
        base = acceleration(u0, full=True)
        H = np.column_stack([acceleration(u0+np.eye(3)[j]*2)-base for j in range(3)])/2
        if wheel is None:
            u = u0 + np.linalg.lstsq(H, target-base, rcond=1e-5)[0]
        else:
            u = u0.copy(); u[2] = wheel
            u[:2] += np.linalg.lstsq(H[:2, :2], target[:2]-base[:2]-H[:2, 2]*(wheel-u0[2]), rcond=1e-5)[0]
        u[:2] = np.clip(u[:2], -sim.env_hip[0], sim.env_hip[0])
        u[2] = np.clip(u[2], -2*sim.env_wheel[3], 2*sim.env_wheel[3])
        self.previous = u
        # Differential correction keeps the two physical legs synchronized.
        corr = 80*(obs['joint_q'][2:]-obs['joint_q'][:2])+3*(obs['joint_qd'][2:]-obs['joint_qd'][:2])
        hips = np.r_[u[:2]+corr, u[:2]-corr]
        self.requested_hips = hips.copy()
        hips = np.clip(hips, -sim.env_hip[3], sim.env_hip[3])
        return hips, np.full(2, u[2]/2)


class Mode(str, Enum):
    UPRIGHT = 'upright'
    RETRACT = 'retract'
    LOWER = 'lower'
    HANG = 'hang'
    PREPARE = 'prepare_swing'
    SWING = 'swing'
    CATCH = 'catch'
    EXTEND = 'extend'
    FAULT = 'fault'


class ModeSwitcher:
    def __init__(self, sim, initial=Mode.UPRIGHT, method='trajectory', duration=1.0, balance_ctrl=None, gains_file=None):
        self.sim, self.mode, self.method, self.duration = sim, Mode(initial), method, duration
        self.inverse = FullModelInverse(sim)
        self.balance = {p: BalanceController(sim, p) for p in ('stand', 'compact', 'hang')}
        if gains_file is not None:
            import json
            gains = json.loads(Path(gains_file).read_text(encoding='utf-8'))
            for pose in ('stand', 'compact'):
                ctrl = self.balance[pose]
                ctrl.K = np.asarray(gains[pose]['K'], float).reshape(4)
                ctrl.P = np.asarray(gains[pose]['P'], float).reshape(4,4)
                if not np.allclose(ctrl.P, ctrl.P.T) or np.linalg.eigvalsh(ctrl.P).min()<=0:
                    raise ValueError(f'{pose}: P must be symmetric positive definite')
                ctrl.c = float(ctrl.limit**2/(ctrl.K@np.linalg.solve(ctrl.P,ctrl.K)))
        self.hang = BalanceController(sim, 'hang', hanging=True)
        self.balance_ctrl = balance_ctrl
        self.entered = sim.data.time; self.events = []
        self.qstart = sim.observe()['joint_q'].copy()
        self.xref = sim.wip_state()[0]; self.vref = 0.0
        self.capture_ref = None; self.caught_at = None

    def change(self, mode, obs, s):
        self.events.append(dict(t=float(obs['t']), source=self.mode.value, target=mode.value))
        self.mode, self.entered, self.qstart = mode, obs['t'], obs['joint_q'].copy()
        self.xref = float(s[0]); self.capture_ref = None
        if mode == Mode.HANG:
            self.xref += 0.8*float(s[2])

    def hang_drive_ctrl(self, obs, v_ref, s=None):
        s = self.sim.wip_state(obs) if s is None else s
        dt = self.sim.dt_ctrl
        self.vref += np.clip(v_ref-self.vref, -0.5*dt, 0.5*dt)
        self.xref += self.vref*dt
        return self.hang(s, [self.xref, np.pi, self.vref, 0])

    def step(self, obs, command=None):
        command = command or {}
        sim = self.sim; s = sim.wip_state(obs); t = obs['t']-self.entered
        if not np.all(np.isfinite(s)) or abs(obs['body_pos'][1]) > 0.5:
            self.change(Mode.FAULT, obs, s)
        if self.mode == Mode.UPRIGHT and command.get('target') == 'hang':
            self.change(Mode.RETRACT, obs, s); t = 0
        if self.mode == Mode.HANG and command.get('target') == 'upright':
            self.change(Mode.PREPARE, obs, s); t = 0
        q = sim.pose_q('compact'); qd = np.zeros(4); qdd = np.zeros(4)
        wheel = None; acc = None
        if self.mode in (Mode.RETRACT, Mode.PREPARE, Mode.EXTEND):
            destination = 'stand' if self.mode == Mode.EXTEND else 'compact'
            q, qd, qdd = quintic(t, 1.5, self.qstart, sim.pose_q(destination))
            hanging = self.mode == Mode.PREPARE
            ctrl = self.hang if hanging else self.balance[destination]
            wheel = ctrl(s, [self.xref, np.pi if hanging else 0, 0, 0])
            if t >= 1.5 and np.max(abs(q-obs['joint_q'])) < 0.025 and abs(s[3]) < 0.4:
                nxt = {Mode.RETRACT: Mode.LOWER, Mode.PREPARE: Mode.SWING, Mode.EXTEND: Mode.UPRIGHT}[self.mode]
                self.change(nxt, obs, s)
        elif self.mode in (Mode.LOWER, Mode.SWING):
            lowering = self.mode == Mode.LOWER
            if lowering or self.method == 'trajectory':
                start, end = (0, np.pi) if lowering else (np.pi, 0)
                angle, vel, aa = quintic(t, 1.0 if lowering else self.duration, start, end)
                # qacc[4] is positive pitch of the pendulum (opposite body_pitch).
                acc = float(aa + 100*wrap(angle-s[1]) + 20*(vel-s[3]))
            else:
                w = sim.P['wip']; p = w['poses']['compact']; g = abs(sim.model.opt.gravity[2])
                E = 0.5*(p['Ip']+w['m_p']*p['d']**2)*s[3]**2+w['m_p']*g*p['d']*(np.cos(s[1])-1)
                velocity = s[3] if abs(s[3]) > 0.05 else -0.2
                wheel = float(np.clip(4*E*velocity, -2*sim.env_wheel[3], 2*sim.env_wheel[3]))
            if lowering and t > 1.0 and abs(wrap(s[1]-np.pi)) < np.deg2rad(5) and abs(s[3]) < 0.4:
                self.change(Mode.HANG, obs, s)
            if not lowering:
                # Capture around a moving equilibrium. Zero-speed capture would
                # reject a successful flip solely because braking is unfinished.
                ref = [s[0], 0, s[2], 0]
                if self.balance['compact'].value(s, ref) < 0.65*self.balance['compact'].c and (self.method == 'energy' or t >= self.duration):
                    self.change(Mode.CATCH, obs, s)
                    self.capture_ref = np.array(ref); self.caught_at = obs['t']
                    self.brake_v0 = float(s[2])
            if t > 8:
                self.change(Mode.FAULT, obs, s)
        elif self.mode == Mode.HANG:
            # Smoothly move from compact to the documented hanging pose.
            q, qd, qdd = quintic(t, 1.0, self.qstart, sim.pose_q('hang'))
            wheel = self.hang_drive_ctrl(obs, command.get('v_ref', 0), s)
        elif self.mode == Mode.CATCH:
            v, acceleration, jerk = quintic(t, 1.4, self.brake_v0, 0.)
            w = sim.P['wip']; p = w['poses']['compact']; g = abs(sim.model.opt.gravity[2])
            a = w['m_w']+w['I_w']/w['r']**2+w['m_p']
            def equilibrium_lean(acceleration):
                return np.arctan(acceleration/g)+np.arcsin(np.clip(w['r']*a*acceleration/(w['m_p']*p['d']*np.hypot(g,acceleration)), -.9,.9))
            lean = equilibrium_lean(acceleration)
            self.capture_ref[0] += float(v)*sim.dt_ctrl
            self.capture_ref[1:3] = [lean, v]
            self.capture_ref[3] = (equilibrium_lean(acceleration+1e-5)-equilibrium_lean(acceleration-1e-5))/2e-5*jerk
            wheel = self.balance_ctrl(obs, self.capture_ref, 'compact') if self.balance_ctrl else self.balance['compact'](s, self.capture_ref)
            wheel += float(w['r']*a*acceleration)
            if t > 2 and abs(s[2]) < 0.08 and abs(s[1]) < 0.08:
                self.change(Mode.EXTEND, obs, s)
        elif self.mode == Mode.UPRIGHT:
            q = sim.pose_q('stand')
            ref = np.array([self.xref, 0, command.get('v_ref', 0), 0])
            self.xref += ref[2]*sim.dt_ctrl
            wheel = self.balance_ctrl(obs, ref, 'stand') if self.balance_ctrl else self.balance['stand'](s, ref)
        elif self.mode == Mode.FAULT:
            return np.zeros(4), np.zeros(2), self.mode.value
        if wheel is not None and self.mode not in (Mode.SWING, Mode.LOWER):
            friction = sim.model.dof_frictionloss[sim.wheel_dadr]
            wheel += float(np.sum(friction*np.tanh(obs['wheel_qd']/0.1)))
        hips, wheels = self.inverse.solve(obs, q, qd, qdd, pitch_acc=acc, wheel=wheel)
        yaw = sim.body_yaw(obs['imu_quat'])
        differential = np.clip(-3*yaw-0.5*obs['imu_gyro'][2], -2, 2)
        wheels += [-differential, differential]
        return hips, wheels, self.mode.value
