"""V2Sim：全组使用 MuJoCo 模型的唯一入口。

    import sys; sys.path.insert(0, str(ROOT/'00_Shared'))     # ROOT = 项目根目录
    from v2sim import V2Sim
    sim = V2Sim(terrain='flat')                  # flat / bumps / stairs_170_280 / stairs_150_300
    obs = sim.reset(pose='stand', seed=0)        # stand / compact / hang
    for k in range(5000):                        # 每步 2 ms，共 10 s
        s = sim.wip_state(obs)                   # [x, θ, ẋ, θ̇]
        tau_w = -K @ s                           # 两个轮子合计
        obs = sim.step(sim.hold_legs(obs, 'stand'), [tau_w/2, tau_w/2])

约定（和项目 README 第 5 节一致）
- 单位 SI。世界坐标 X 向前、Y 向左、Z 向上。
- 关节力矩 tau_joint 的顺序：[hip_L_B, hip_L_C, hip_R_B, hip_R_C]；关节角 q_B、q_C 从机身 +x 量起，绕 -Y 为正。
- 轮子力矩 tau_wheel 的顺序：[wheel_L, wheel_R]；为正时车向前加速。
- 简化模型状态 s = [x, θ, ẋ, θ̇]：x 是轮轴向前的位移，θ 是摆（机身 + 8 根杆）质心相对轮轴、偏离竖直向上的角度，
  0 = 倒立，±π = 吊挂，向前倾为正。
- 机身俯仰 θ_b：绕 -Y 为正（机头抬起为正），吊挂时约为 π。
- 每次 step() 前进一个控制周期（JSON 里 sim.control_period，默认 2 ms）。电机按 JSON 的电机模型限幅：
  峰值力矩，加上随转速下降的上限（只在电机做正功时生效，制动时允许到峰值）。

命令行：
    python v2sim.py --terrain stairs_170_280 --pose hang          # 打开可交互的查看窗口（腿保持姿态，轮子不出力）
    python v2sim.py --pose stand --snapshot stand.png             # 只存一张图
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/'model'))
import build_mjcf as bm  # noqa: E402

HIP_ACT = ('hip_L_B', 'hip_L_C', 'hip_R_B', 'hip_R_C')
WHEEL_ACT = ('wheel_L', 'wheel_R')
HIP_JNT = ('qB_L', 'qC_L', 'qB_R', 'qC_R')
WHEEL_JNT = ('wheel_L', 'wheel_R')
PEND_BODIES = ('torso', 'BA_L', 'AO_L', 'CD_L', 'DO_L', 'BA_R', 'AO_R', 'CD_R', 'DO_R')
_OBJ = mujoco.mjtObj


def _id(m, kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    if i < 0:
        raise KeyError(f'模型里没有 {name}')
    return i


class V2Sim:
    def __init__(self, terrain='flat', pose='stand', noise=False, motor_friction=True, armature=True,
                 seed=None, rebuild=False):
        """terrain: flat / bumps / stairs_170_280 / stairs_150_300
        noise: IMU 加噪声（标准差见 JSON 的 sim.imu_noise_std）
        motor_friction / armature: 关掉电机的库仑摩擦 / 转子惯量，用于和不含这些项的解析模型对比
        rebuild: 强制重新生成 XML（参数 JSON 比 XML 新时会自动重新生成）"""
        self.P = bm.load_params(); self.fb = bm.FiveBar(self.P); self.poses = bm.pose_table(self.P, self.fb)
        self.terrain = terrain
        self.xml_path = bm.ensure_built(terrain, force=rebuild)
        self.model = m = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(m)
        sim = self.P['sim']
        self.dt_ctrl = sim['control_period']; self.n_sub = max(1, round(self.dt_ctrl/m.opt.timestep))
        self.noise = noise; self.noise_std = sim['imu_noise_std']
        self.r = self.fb.r

        self.hip_act = np.array([_id(m, _OBJ.mjOBJ_ACTUATOR, n) for n in HIP_ACT])
        self.wheel_act = np.array([_id(m, _OBJ.mjOBJ_ACTUATOR, n) for n in WHEEL_ACT])
        jid = lambda n: _id(m, _OBJ.mjOBJ_JOINT, n)
        self.hip_qadr = np.array([m.jnt_qposadr[jid(n)] for n in HIP_JNT]); self.hip_dadr = np.array([m.jnt_dofadr[jid(n)] for n in HIP_JNT])
        self.wheel_qadr = np.array([m.jnt_qposadr[jid(n)] for n in WHEEL_JNT]); self.wheel_dadr = np.array([m.jnt_dofadr[jid(n)] for n in WHEEL_JNT])
        self.pas_qadr = {n: m.jnt_qposadr[jid(n)] for n in ('A_L', 'D_L', 'A_R', 'D_R')}
        self.torso = _id(m, _OBJ.mjOBJ_BODY, 'torso')
        self.wheel_body = [_id(m, _OBJ.mjOBJ_BODY, 'wheel_L'), _id(m, _OBJ.mjOBJ_BODY, 'wheel_R')]
        self.pend_body = [_id(m, _OBJ.mjOBJ_BODY, n) for n in PEND_BODIES]
        self.pin_eq = [_id(m, _OBJ.mjOBJ_EQUALITY, 'axle_pin_L'), _id(m, _OBJ.mjOBJ_EQUALITY, 'axle_pin_R')]
        self.tire_geom = [_id(m, _OBJ.mjOBJ_GEOM, 'tire_L'), _id(m, _OBJ.mjOBJ_GEOM, 'tire_R')]
        self.stair_geom = [i for i in range(m.ngeom) if (mujoco.mj_id2name(m, _OBJ.mjOBJ_GEOM, i) or '').startswith('stair_')]
        sens = lambda n: m.sensor_adr[_id(m, _OBJ.mjOBJ_SENSOR, n)]
        self.s_quat, self.s_gyro, self.s_acc = sens('imu_quat'), sens('imu_gyro'), sens('imu_acc')

        mot = self.P['motors']
        jm = mot[self.P['joint_motor']['name']]['model']; wm = mot[self.P['wheel_hub'].split(' (')[0]]['model']
        env = lambda mm: (mm['ctrl_limit_Nm'], mm['speed_envelope']['tau_stall_equiv_Nm'], mm['speed_envelope']['noload_rad_s'], mm['continuous_limit_Nm'])
        self.env_hip, self.env_wheel = env(jm), env(wm)
        if not motor_friction:
            m.dof_frictionloss[np.r_[self.hip_dadr, self.wheel_dadr]] = 0.0
        if not armature:
            m.dof_armature[np.r_[self.hip_dadr, self.wheel_dadr]] = 0.0
        self._nominal = dict(body_mass=m.body_mass.copy(), body_inertia=m.body_inertia.copy(),
                             geom_friction=m.geom_friction.copy(), geom_size=m.geom_size.copy(), geom_pos=m.geom_pos.copy())
        self._renderer = None; self._frames = []; self._rec_fps = None; self._rec_cam = 'side'; self._next_frame = 0.0
        self.log_enabled = False
        self.reset(pose=pose, seed=seed)

    # ------------------------------------------------------------------ reset / step
    def reset(self, pose='stand', seed=None, x0=0.0, theta=0.0, lift=0.0, randomize=False):
        """把机器人放到某个姿态，轮子刚好接触地面。
        pose: stand / compact / hang，或者机身坐标里的 O 点 (x, z)
        theta: 整体绕轮轴转一个角度（rad），向前倾为正，用来给初始扰动
        lift: 整体抬高（m），例如和 pin_axle() 一起用，让轮子离地
        randomize: 随机化摩擦（0.4–0.9）、整机质量（±10%）、台阶高度（每级 ±10 mm）"""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        for k, v in self._nominal.items():
            getattr(m, k)[:] = v
        self.rng = np.random.default_rng(seed)
        if randomize:
            self._randomize()
        if isinstance(pose, str):
            ps = self.poses[pose]; O, thb = ps['O'], ps['theta_b']
        else:
            O, thb = np.asarray(pose, float), 0.0
        qb, qc = self.fb.ik(O); ra, rd, _ = self.fb.passive(qb, qc)
        for S, k in (('L', 0), ('R', 2)):
            d.qpos[self.hip_qadr[k]] = qb; d.qpos[self.hip_qadr[k+1]] = qc
            d.qpos[self.pas_qadr['A_'+S]] = ra; d.qpos[self.pas_qadr['D_'+S]] = rd
        d.qpos[self.wheel_qadr] = 0.0
        thb = thb-theta                                    # 摆角 θ 增加 = 机身绕 -Y 反向转
        R = np.array([[math.cos(thb), -math.sin(thb)], [math.sin(thb), math.cos(thb)]])
        Ow = R@O
        z_axle = self.terrain_height(x0)+self.r+lift
        d.qpos[0:3] = [x0-Ow[0], 0.0, z_axle-Ow[1]]
        d.qpos[3:7] = bm.quat_minus_y(thb)
        for i in self.pin_eq:
            self._eq_active(i, False)
        mujoco.mj_forward(m, d)
        self._thb_prev = None; self._phi_prev = [None, None]; self._x_off = 0.0
        self._stats = dict(n=0, sq=np.zeros(6), peak=np.zeros(6))
        self.log = {k: [] for k in ('t', 'qpos', 'qvel', 'ctrl', 'wip')}
        self._frames = []; self._next_frame = 0.0
        obs = self.observe()
        x_now = self._wip_raw(obs)[0]
        self._x_off = x0-x_now                              # 让 wip_state 的 x 从 x0 开始
        return obs

    def step(self, tau_joint, tau_wheel):
        """施加力矩，前进一个控制周期，返回新的观测量。力矩先按电机模型限幅。"""
        m, d = self.model, self.data
        tj = np.asarray(tau_joint, float).reshape(4); tw = np.asarray(tau_wheel, float).reshape(2)
        if not (np.all(np.isfinite(tj)) and np.all(np.isfinite(tw))):
            raise ValueError('力矩里有 NaN/inf')
        for _ in range(self.n_sub):
            d.ctrl[self.hip_act] = self.limit(tj, d.qvel[self.hip_dadr], self.env_hip)
            d.ctrl[self.wheel_act] = self.limit(tw, d.qvel[self.wheel_dadr], self.env_wheel)
            mujoco.mj_step(m, d)
        if not np.all(np.isfinite(d.qpos)):
            raise FloatingPointError(f't={d.time:.3f}s 仿真发散（qpos 出现 NaN）')
        u = np.r_[d.ctrl[self.hip_act], d.ctrl[self.wheel_act]]
        st = self._stats; st['n'] += 1; st['sq'] += u*u; st['peak'] = np.maximum(st['peak'], np.abs(u))
        obs = self.observe()
        if self.log_enabled:
            for k, v in (('t', d.time), ('qpos', d.qpos.copy()), ('qvel', d.qvel.copy()), ('ctrl', u), ('wip', self.wip_state(obs))):
                self.log[k].append(v)
        if self._rec_fps and d.time >= self._next_frame:
            self._frames.append(self.render(self._rec_cam)); self._next_frame += 1.0/self._rec_fps
        return obs

    @staticmethod
    def limit(tau, omega, env):
        """电机限幅：|τ| ≤ 峰值；电机做正功（τ·ω > 0）时再加转速包络 τ0·(1 − |ω|/ω0)。"""
        peak, t0, w0, _ = env
        motoring = np.clip(t0*(1-np.abs(omega)/w0), 0.0, peak)
        lim = np.where(tau*omega > 0, motoring, peak)
        return np.clip(tau, -lim, lim)

    # ------------------------------------------------------------------ observation
    def observe(self):
        """观测量。前一部分真机也能测到；后一部分（body_*、contacts）是仿真才有的真值，只用于调试和画图。"""
        m, d = self.model, self.data
        gyro = d.sensordata[self.s_gyro:self.s_gyro+3].copy(); acc = d.sensordata[self.s_acc:self.s_acc+3].copy()
        if self.noise:
            gyro += self.rng.normal(0, self.noise_std['gyro_rad_s'], 3); acc += self.rng.normal(0, self.noise_std['accel_m_s2'], 3)
        return dict(
            t=d.time,
            imu_quat=d.sensordata[self.s_quat:self.s_quat+4].copy(),   # 机身姿态 (w, x, y, z)，机身 → 世界
            imu_gyro=gyro,                                             # 机身坐标下的角速度 rad/s
            imu_acc=acc,                                               # 机身坐标下的比力 m/s²（静止时约 +9.81 朝上）
            joint_q=d.qpos[self.hip_qadr].copy(), joint_qd=d.qvel[self.hip_dadr].copy(),
            wheel_q=d.qpos[self.wheel_qadr].copy(), wheel_qd=d.qvel[self.wheel_dadr].copy(),  # 轮子相对 AO 的转角，向前滚为正
            # ---- 以下是仿真真值 ----
            body_pos=d.qpos[0:3].copy(), body_quat=d.qpos[3:7].copy(),
            body_vel=d.qvel[0:6].copy(),                               # [世界坐标线速度 3, 机身坐标角速度 3]
            contacts=self.contact_forces(),
        )

    def contact_forces(self):
        """{机器人上的几何体名: 法向力 N}，只列出正在接触地形的。"""
        m, d = self.model, self.data
        out, f6 = {}, np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            g = c.geom1 if m.geom_bodyid[c.geom1] != 0 else c.geom2
            mujoco.mj_contactForce(m, d, i, f6)
            name = mujoco.mj_id2name(m, _OBJ.mjOBJ_GEOM, g) or f'geom{g}'
            out[name] = out.get(name, 0.0)+float(f6[0])
        return out

    # ------------------------------------------------------------------ simplified-model state
    def body_pitch(self, quat):
        """机身俯仰 θ_b（绕 -Y，机头抬起为正，吊挂约 π），用机身 y 轴确定纵平面，偏航也能用。"""
        R = np.empty(9); mujoco.mju_quat2Mat(R, np.asarray(quat, float)); R = R.reshape(3, 3)
        ex, ey = R[:, 0], R[:, 1]
        fwd = np.cross(ey, [0, 0, 1.0]); n = np.linalg.norm(fwd)
        fwd = fwd/n if n > 1e-9 else np.array([1.0, 0, 0])
        return math.atan2(ex[2], ex@fwd)

    def body_yaw(self, quat):
        """偏航角 ψ（绕世界 +Z，从上往下看逆时针为正），由机身 y 轴的水平方向算，机身倒置时也成立。
        左右轮差动：τ_R > τ_L 时 ψ 增大（向左转）。"""
        R = np.empty(9); mujoco.mju_quat2Mat(R, np.asarray(quat, float)); ey = R.reshape(3, 3)[:, 1]
        return math.atan2(-ey[0], ey[1])

    def _beta(self, q4):
        c, O = self.fb.pend_com(q4); v = c-O
        return math.atan2(v[0], v[1])

    def _wip_raw(self, obs):
        q, qd = obs['joint_q'], obs['joint_qd']
        thb = self.body_pitch(obs['imu_quat'])
        if self._thb_prev is not None:
            thb = self._thb_prev+bm.wrap(thb-self._thb_prev)
        self._thb_prev = thb
        thb_d = -obs['imu_gyro'][1]
        h = 1e-5
        beta = self._beta(q); beta_d = (self._beta(q+qd*h)-self._beta(q-qd*h))/(2*h)
        theta = bm.wrap(beta-thb); theta_d = beta_d-thb_d
        xs, xds = [], []
        for k, (i, j) in enumerate(((0, 1), (2, 3))):
            phi = self.fb.passive(q[i], q[j])[2]
            if self._phi_prev[k] is not None:
                phi = self._phi_prev[k]+bm.wrap(phi-self._phi_prev[k])
            self._phi_prev[k] = phi
            qp, qm = q.copy(), q.copy(); qp[[i, j]] += qd[[i, j]]*h; qm[[i, j]] -= qd[[i, j]]*h
            phi_d = bm.wrap(self.fb.passive(qp[i], qp[j])[2]-self.fb.passive(qm[i], qm[j])[2])/(2*h)
            xs.append(self.r*(obs['wheel_q'][k]-thb-phi)); xds.append(self.r*(obs['wheel_qd'][k]-thb_d-phi_d))
        return np.array([np.mean(xs), theta, np.mean(xds), theta_d])

    def wip_state(self, obs=None):
        """简化模型状态 [x, θ, ẋ, θ̇]，只用真机能测到的量（IMU 姿态和角速度 + 关节编码器 + 轮子编码器）算。
        假设轮子不打滑、机身侧倾很小。x 从 reset() 的 x0 开始。"""
        s = self._wip_raw(obs if obs is not None else self.observe())
        s[0] += self._x_off
        return s

    def pendulum_angle_truth(self):
        """仿真真值：摆的质心相对两轮轴中点的角度 θ（和 wip_state 同一个定义），用来核对。"""
        m, d = self.model, self.data
        ms = m.body_mass[self.pend_body]; c = (ms[:, None]*d.xipos[self.pend_body]).sum(0)/ms.sum()
        axle = d.xpos[self.wheel_body].mean(0)
        ey = d.xmat[self.torso].reshape(3, 3)[:, 1]; fwd = np.cross(ey, [0, 0, 1.0]); fwd /= np.linalg.norm(fwd)
        v = c-axle
        return math.atan2(v@fwd, v[2])

    def leg_O(self, obs=None):
        """两侧 O 点在机身坐标里的位置 [[x_L, z_L], [x_R, z_R]]（由关节角正解）。"""
        q = (obs or self.observe())['joint_q']
        return np.array([self.fb.points(q[0], q[1])[2], self.fb.points(q[2], q[3])[2]])

    # ------------------------------------------------------------------ helpers
    def pose_q(self, target):
        """关节角目标 [qB_L, qC_L, qB_R, qC_R]。target 可以是：
        姿态名 'stand' / 'compact' / 'hang'；2 个数 = O 点在机身坐标里的 (x, z)，两侧相同；4 个数 = 直接给关节角。"""
        if isinstance(target, str):
            ps = self.poses[target]; return np.array([ps['qB'], ps['qC'], ps['qB'], ps['qC']])
        t = np.asarray(target, float)
        if t.shape == (4,):
            return t
        qb, qc = self.fb.ik(t)
        return np.array([qb, qc, qb, qc])

    def hold_legs(self, obs, target='stand', kp=300.0, kd=6.0):
        """简单的关节 PD，把腿保持在某个姿态，返回 4 个关节力矩。只是方便用，控制器可以换成自己的。"""
        return kp*(self.pose_q(target)-obs['joint_q'])-kd*obs['joint_qd']

    def pin_axle(self, on=True):
        """把两个轮轴钉在当前位置（轮子仍可自由转动），用来做"轮轴固定"的对比试验。"""
        m, d = self.model, self.data
        for i, b in zip(self.pin_eq, self.wheel_body):
            if on:
                m.eq_data[i, 0:3] = 0.0; m.eq_data[i, 3:6] = d.xpos[b]
            self._eq_active(i, on)
        mujoco.mj_forward(m, d)

    def _eq_active(self, i, on):
        if hasattr(self.data, 'eq_active'):
            self.data.eq_active[i] = int(on)
        else:
            self.model.eq_active[i] = int(on)

    def terrain_height(self, x, y=0.0):
        """地形在 (x, y) 处的高度。"""
        m = self.model; h = 0.0
        for g in self.stair_geom:
            px, sx, top = m.geom_pos[g, 0], m.geom_size[g, 0], m.geom_pos[g, 2]+m.geom_size[g, 2]
            if px-sx <= x <= px+sx:
                h = max(h, top)
        if m.nhfield:
            g = next(i for i in range(m.ngeom) if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_HFIELD)
            hf = m.geom_dataid[g]; nr, nc = m.hfield_nrow[hf], m.hfield_ncol[hf]
            rx, ry, ez, _ = m.hfield_size[hf]; pos = m.geom_pos[g]
            data = m.hfield_data[m.hfield_adr[hf]:m.hfield_adr[hf]+nr*nc].reshape(nr, nc)
            c = (x-pos[0]+rx)/(2*rx)*(nc-1); r_ = (y-pos[1]+ry)/(2*ry)*(nr-1)
            if 0 <= c <= nc-1 and 0 <= r_ <= nr-1:
                c0, r0 = min(int(c), nc-2), min(int(r_), nr-2); fc, fr = c-c0, r_-r0
                v = (data[r0, c0]*(1-fc)*(1-fr)+data[r0, c0+1]*fc*(1-fr)+data[r0+1, c0]*(1-fc)*fr+data[r0+1, c0+1]*fc*fr)
                h = max(h, pos[2]+v*ez)
        return float(h)

    def _randomize(self):
        m, rng = self.model, self.rng
        mu = rng.uniform(*self.P['sim']['friction']['robustness_range'])
        m.geom_friction[self.tire_geom, 0] = mu
        k = rng.uniform(0.9, 1.1); m.body_mass[1:] *= k; m.body_inertia[1:] *= k
        if self.stair_geom:
            h, _ = bm.STAIRS[self.terrain]; top = 0.0
            for i, g in enumerate(sorted(self.stair_geom, key=lambda g: m.geom_pos[g, 0])):
                top += h+rng.uniform(-0.01, 0.01)
                m.geom_size[g, 2] = top/2; m.geom_pos[g, 2] = top/2
        self.randomized = dict(tire_friction=mu, mass_scale=k)

    def linearize(self, eps=1e-6):
        """在当前状态做数值线性化（mujoco.mjd_transitionFD）：x[k+1] = A x[k] + B u[k]，
        步长是一个物理步（model.opt.timestep），x = [qpos 的切空间（nv）, qvel（nv）]，u = 6 个执行器（不含限幅）。"""
        m, d = self.model, self.data
        A = np.zeros((2*m.nv+m.na, 2*m.nv+m.na)); B = np.zeros((2*m.nv+m.na, m.nu))
        mujoco.mjd_transitionFD(m, d, eps, True, A, B, None, None)
        return A, B

    def stats(self):
        """自 reset() 以来每个执行器的峰值和 RMS 力矩，以及和额定值的比较。"""
        st = self._stats; n = max(st['n'], 1); rms = np.sqrt(st['sq']/n)
        rated = np.r_[[self.env_hip[3]]*4, [self.env_wheel[3]]*2]
        return {name: dict(peak=float(st['peak'][i]), rms=float(rms[i]), rated=float(rated[i]), rms_ok=bool(rms[i] <= rated[i]))
                for i, name in enumerate(HIP_ACT+WHEEL_ACT)}

    # ------------------------------------------------------------------ pictures / video
    def render(self, camera='side', width=960, height=540):
        if self._renderer is None or self._renderer_size != (width, height):
            self._renderer = mujoco.Renderer(self.model, height=height, width=width); self._renderer_size = (width, height)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render().copy()

    def snapshot(self, path, camera='iso', width=960, height=540):
        import matplotlib.image as mpimg
        mpimg.imsave(str(path), self.render(camera, width, height)); return Path(path)

    def start_recording(self, fps=30, camera='iso'):
        """开始录像。camera: iso（斜前上方，默认）/ side（正侧面）/ front（正前方）/ chase（左后上方，看前方路面）。"""
        self._rec_fps, self._rec_cam, self._frames, self._next_frame = fps, camera, [], self.data.time

    def save_video(self, path):
        """存成 mp4（需要 imageio + imageio-ffmpeg）；没有的话自动改存 gif。返回实际保存的路径。"""
        path = Path(path); frames, fps = self._frames, self._rec_fps or 30
        self._rec_fps = None
        if not frames:
            raise RuntimeError('没有录到画面：先调用 start_recording()')
        if path.suffix.lower() == '.mp4':
            try:
                import imageio.v2 as imageio
                imageio.mimsave(str(path), frames, fps=fps, macro_block_size=1); return path
            except Exception as e:  # noqa: BLE001
                print(f'mp4 保存失败（{type(e).__name__}），改存 gif'); path = path.with_suffix('.gif')
        from PIL import Image
        ims = [Image.fromarray(f) for f in frames[::max(1, round(fps/15))]]
        ims[0].save(str(path), save_all=True, append_images=ims[1:], duration=int(1000/min(fps, 15)), loop=0)
        return path

    def view(self, controller=None, duration=None):
        """打开 MuJoCo 的交互窗口。controller(sim, obs) -> (tau_joint, tau_wheel)，不给就用 hold_legs 保持当前姿态。"""
        import mujoco.viewer
        q_hold = self.observe()['joint_q'].copy()
        ctrl = controller or (lambda s, o: (s.hold_legs(o, q_hold), np.zeros(2)))
        obs = self.observe(); t_end = None if duration is None else self.data.time+duration
        with mujoco.viewer.launch_passive(self.model, self.data) as v:
            while v.is_running() and (t_end is None or self.data.time < t_end):
                t0 = time.perf_counter()
                obs = self.step(*ctrl(self, obs)); v.sync()
                time.sleep(max(0.0, self.dt_ctrl-(time.perf_counter()-t0)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='查看 V2 机器人模型')
    ap.add_argument('--terrain', default='flat', choices=bm.TERRAINS)
    ap.add_argument('--pose', default='hang', choices=('stand', 'compact', 'hang'))
    ap.add_argument('--x0', type=float, default=0.0)
    ap.add_argument('--snapshot', help='只存一张图（png），不打开窗口')
    ap.add_argument('--camera', default='iso', choices=('side', 'iso', 'front', 'chase'))
    a = ap.parse_args()
    s = V2Sim(terrain=a.terrain); s.reset(pose=a.pose, x0=a.x0)
    if a.snapshot:
        print('saved', s.snapshot(a.snapshot, camera=a.camera))
    else:
        s.view()
