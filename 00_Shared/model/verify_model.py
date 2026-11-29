"""对照解析值检查 MuJoCo 模型（A1 的验收标准）。结果写在本文件夹的 verify/ 里：report.txt、图片、视频。

python verify_model.py

检查项
 1. 四种地形都能加载；整机质量和 JSON 一致
 2. 三个姿态的几何：O 点位置、闭链闭合误差、摆的质心距离 d
 3. 四种地形上吊挂静止 1 s 不发散
 4. 静力矩（轮轴固定、轮子离地、关掉电机摩擦）：站姿 6.57 N·m、吊挂 9.40 N·m，误差 < 5%
 5. 吊挂小幅摆动频率：轮子在地面自由滚动 1.16 Hz；轮轴固定 1.01 Hz（误差 < 5%）
 6. 不加控制的倒立：偏差发散速率，轮子自由 7.0 /s；轮轴固定 5.48 /s（误差 < 10%）
 7. 电机限幅：峰值和转速包络
 8. 演示：站姿 LQR 平衡 + 推一下（只报告结果，不算验收），录视频 stand_lqr_push.mp4
 9. 演示：站姿以 1 m/s 开过起伏路面（腿锁死，不做悬挂），录视频 bumps_drive.mp4
"""
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:  # noqa: BLE001
    pass
import mujoco  # noqa: E402
import build_mjcf as bm  # noqa: E402
from v2sim import V2Sim  # noqa: E402

OUT = HERE/'verify'; OUT.mkdir(exist_ok=True)
P = bm.load_params(); W = P['wip']; PO = P['poses']; SW = P['swing']
ROWS = []


def row(test, item, value, target=None, tol=None, unit='', info=False):
    if target is None:
        ok = None
    else:
        err = abs(value-target)/abs(target) if target else abs(value)
        ok = bool(err <= tol)
    ROWS.append(dict(test=test, item=item, value=value, target=target, tol=tol, unit=unit, ok=(None if info else ok)))
    tag = 'INFO' if info or ok is None else ('PASS' if ok else 'FAIL')
    tgt = '' if target is None else f'   target {target:.4g}{unit}  (tol {tol*100:.0f}%)'
    print(f'  [{tag}] {item}: {value:.5g}{unit}{tgt}', flush=True)


def run(name, fn):
    print(f'\n== {name}', flush=True)
    t0 = time.time()
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        ROWS.append(dict(test=name, item='exception', value=None, target=None, tol=None, unit='', ok=False,
                         error=f'{type(e).__name__}: {e}'))
        print('  [FAIL] exception:', type(e).__name__, e); traceback.print_exc()
    print(f'  ({time.time()-t0:.1f} s)', flush=True)


def hold_pid(sim, target, state, kp=400.0, ki=3000.0, kd=8.0):
    """带积分的关节保持，静态时没有偏差（只在验证里用）。"""
    obs = sim.observe(); e = sim.pose_q(target)-obs['joint_q']
    state['I'] = state.get('I', np.zeros(4))+e*sim.dt_ctrl
    return kp*e+ki*state['I']-kd*obs['joint_qd']


def theta_err(sim, s, pose):
    return bm.wrap(s[1]-(math.pi if pose == 'hang' else 0.0))


# ---------------------------------------------------------------- 1
def t_load():
    for t in bm.TERRAINS:
        sim = V2Sim(terrain=t)
        m = sim.model
        row('load', f'{t}: nq={m.nq} nv={m.nv} nu={m.nu} 整机质量', float(m.body_mass.sum()),
            P['mass_budget_kg']['total_by_hub'][P['wheel_hub']], 1e-4, ' kg')


# ---------------------------------------------------------------- 2
def t_geometry():
    sim = V2Sim(terrain='flat')
    m, d = sim.model, sim.data
    for pose in ('stand', 'compact', 'hang'):
        sim.reset(pose=pose)
        gap = max(np.linalg.norm((d.site(f'O_AO_{S}').xpos-d.site(f'O_DO_{S}').xpos)[[0, 2]]) for S in 'LR')
        row('geometry', f'{pose}: 闭链在 O 点的闭合误差', gap*1000, 0.0, 1e-3, ' mm')
        R = d.xmat[sim.torso].reshape(3, 3)
        Ob = R.T@(d.site('O_AO_L').xpos-d.xpos[sim.torso])
        key = {'stand': 'standing_inverted', 'compact': 'compact_flip', 'hang': 'hanging'}[pose]
        row('geometry', f'{pose}: O 点 z（机身坐标）', Ob[2], PO[key]['O_body'][1], 1e-4, ' m')
        ms = m.body_mass[sim.pend_body]; c = (ms[:, None]*d.xipos[sim.pend_body]).sum(0)/ms.sum()
        dd = np.linalg.norm(c-d.xpos[sim.wheel_body].mean(0))
        row('geometry', f'{pose}: 摆的质心到轮轴 d', dd, W['poses'][pose]['d'], 0.01, ' m')
        row('geometry', f'{pose}: 摆角 θ 真值 vs wip_state 之差', abs(bm.wrap(sim.pendulum_angle_truth()-sim.wip_state()[1])), 0.0, 1e-6, ' rad')
        wz = d.xpos[sim.wheel_body][:, 2].mean()
        row('geometry', f'{pose}: 轮心高度', wz, sim.r, 1e-3, ' m')


# ---------------------------------------------------------------- 3
def t_terrains():
    for t in bm.TERRAINS:
        sim = V2Sim(terrain=t); obs = sim.reset(pose='hang'); z0 = obs['body_pos'][2]
        st = {}
        for _ in range(500):
            obs = sim.step(hold_pid(sim, 'hang', st), [0, 0])
        drift = abs(obs['body_pos'][2]-z0)
        row('terrain', f'{t}: 吊挂静止 1 s 后机身高度变化', drift*1000, 0.0, 10.0, ' mm')
        try:
            sim.snapshot(OUT/f'scene_{t}_hang.png', camera='iso')
            sim.reset(pose='stand'); sim.snapshot(OUT/f'scene_{t}_stand.png', camera='iso')
        except Exception as e:  # noqa: BLE001
            print('  （截图失败，跳过）', type(e).__name__, e)


# ---------------------------------------------------------------- 4
def t_static():
    for pose, key in (('stand', 'standing_inverted'), ('hang', 'hanging')):
        sim = V2Sim(terrain='flat', motor_friction=False)
        sim.reset(pose=pose, lift=0.02); sim.pin_axle(True)
        st, acc = {}, []
        for k in range(2000):
            obs = sim.observe(); s = sim.wip_state(obs); e = theta_err(sim, s, pose)
            tw = 60.0*e+8.0*s[3]                         # 轮子驱动扶住摆（轮轴已固定）
            sim.step(hold_pid(sim, pose, st), [tw/2, tw/2])
            if k >= 1500:
                acc.append(sim.data.ctrl[sim.hip_act].copy())
        tau = np.mean(acc, 0); ref = PO[key]['joint_tau']
        print(f'  {pose}: 关节力矩 [L_B, L_C, R_B, R_C] = {np.round(tau, 3)}，解析 [B, C] = {np.round(ref, 3)}')
        for i, n in enumerate(('L_B', 'L_C', 'R_B', 'R_C')):
            row('static', f'{pose}: |τ_{n}|', abs(tau[i]), abs(ref[i % 2]), 0.05, ' N·m')
        row('static', f'{pose}: 符号和解析一致（B、C 反号）', float(np.sign(tau[0]) == -np.sign(tau[1])), 1.0, 0.0)


# ---------------------------------------------------------------- 5/6
def free_response(pose, pinned, theta0, T, fit=None):
    sim = V2Sim(terrain='flat', motor_friction=False)
    sim.reset(pose=pose, theta=theta0, lift=0.02 if pinned else 0.0)
    if pinned:
        sim.pin_axle(True)
    st, ts, th = {}, [], []
    for _ in range(int(T/sim.dt_ctrl)):
        obs = sim.step(hold_pid(sim, pose, st), [0, 0])
        s = sim.wip_state(obs); ts.append(obs['t']); th.append(theta_err(sim, s, pose))
        if abs(th[-1]) > 1.0:
            break
    return np.array(ts), np.array(th), sim


def t_swing():
    for pinned, target, label in ((False, SW['hanging_small_swing_Hz']['wheels_free'], '轮子自由滚动'),
                                  (True, SW['hanging_small_swing_Hz']['wheels_locked'], '轮轴固定')):
        ts, th, _ = free_response('hang', pinned, math.radians(3), 8.0)
        sel = ts > 0.3; t2, y = ts[sel], th[sel]
        zc = t2[1:][(y[:-1] < 0) & (y[1:] >= 0)]           # 向上过零的时刻
        freq = (len(zc)-1)/(zc[-1]-zc[0]) if len(zc) >= 3 else float('nan')
        row('swing', f'吊挂摆动频率（{label}）', freq, target, 0.05, ' Hz')
        row('swing', f'吊挂最后 2 s 的最大摆角（{label}，初始 3°）', math.degrees(np.abs(th[ts > ts[-1]-2]).max()), info=True, unit='°')


def t_diverge():
    for pinned, target, label in ((False, W['poses']['stand']['natural_rate_per_s'], '轮子自由'),
                                  (True, W['poses']['stand']['natural_rate_fixed_axle_per_s'], '轮轴固定')):
        ts, th, _ = free_response('stand', pinned, math.radians(0.3), 2.5)
        a = np.abs(th); sel = (a > math.radians(2)) & (a < math.radians(20))
        rate = np.polyfit(ts[sel], np.log(a[sel]), 1)[0] if sel.sum() > 5 else float('nan')
        row('diverge', f'不加控制的倒立，偏差发散速率（{label}）', rate, target, 0.10, ' /s')
        row('diverge', f'倒立 {ts[-1]:.2f} s 后的倾角（{label}）', math.degrees(th[-1]), info=True, unit='°')


# ---------------------------------------------------------------- 7
def t_limits():
    sim = V2Sim(terrain='flat'); sim.reset(pose='hang')
    sim.step([100, -100, 100, -100], [100, -100])
    u = np.r_[sim.data.ctrl[sim.hip_act], sim.data.ctrl[sim.wheel_act]]
    row('limits', '关节力矩被限到峰值', float(np.abs(u[:4]).max()), sim.env_hip[0], 1e-9, ' N·m')
    row('limits', '轮子力矩被限到峰值', float(np.abs(u[4:]).max()), sim.env_wheel[0], 1e-9, ' N·m')
    peak, t0, w0, _ = sim.env_wheel
    got = float(V2Sim.limit(np.array([22.0]), np.array([50.0]), sim.env_wheel)[0])
    row('limits', '轮子 50 rad/s 时可用力矩（电机做正功）', got, t0*(1-50/w0), 1e-9, ' N·m')


# ---------------------------------------------------------------- 8
def wip_lqr(pose='stand', Q=(1, 100, 1, 1), R=1.0, dt=0.002):
    """简化模型上的离散 LQR（只用 NumPy），τ = -K s。"""
    r, mp, mw, Iw = W['r'], W['m_p'], W['m_w'], W['I_w']; d, Ip = W['poses'][pose]['d'], W['poses'][pose]['Ip']
    a = mw+Iw/r**2+mp; J = Ip+mp*d*d; M = np.array([[a, mp*d], [mp*d, J]]); Mi = np.linalg.inv(M)
    A = np.zeros((4, 4)); A[0, 2] = A[1, 3] = 1; A[2:, 1] = Mi@[0, mp*9.81*d]
    B = np.zeros((4, 1)); B[2:, 0] = Mi@[1/r, -1]
    Ad = np.eye(4)+A*dt+A@A*dt*dt/2; Bd = (np.eye(4)*dt+A*dt*dt/2)@B
    Qm, Rm, Pm = np.diag(Q), np.array([[R]]), np.diag(Q).astype(float)
    for _ in range(20000):
        K = np.linalg.solve(Rm+Bd.T@Pm@Bd, Bd.T@Pm@Ad); Pn = Qm+Ad.T@Pm@(Ad-Bd@K)
        if np.abs(Pn-Pm).max() < 1e-10:
            break
        Pm = Pn
    return K.ravel()


def t_balance():
    K = wip_lqr('stand'); print('  LQR K =', np.round(K, 3))
    sim = V2Sim(terrain='flat'); obs = sim.reset(pose='stand', theta=math.radians(2))
    sim.start_recording(fps=30, camera='iso')
    st, th = {}, []
    for k in range(3000):                                    # 6 s
        if 1000 <= k < 1050:
            sim.data.xfrc_applied[sim.torso, 0] = 30.0       # t = 2 s 时向前推 0.1 s（3 N·s）
        else:
            sim.data.xfrc_applied[sim.torso, 0] = 0.0
        s = sim.wip_state(obs); tw = float(-K@s)
        obs = sim.step(hold_pid(sim, 'stand', st), [tw/2, tw/2]); th.append(abs(s[1]))
    s = sim.wip_state(obs)
    row('balance', '站姿 LQR：推一下以后的最大倾角', math.degrees(max(th[1000:])), info=True, unit='°')
    row('balance', '站姿 LQR：6 s 时倾角', math.degrees(abs(s[1])), info=True, unit='°')
    row('balance', '站姿 LQR：6 s 时位置', s[0], info=True, unit=' m')
    for n, v in sim.stats().items():
        print(f'    {n}: peak {v["peak"]:.2f}  rms {v["rms"]:.2f}  (rated {v["rated"]:.0f})')
    if sim._frames:
        print('  video:', sim.save_video(OUT/'stand_lqr_push.mp4'))


def t_bumps_drive(v_max=1.0, acc=0.25, T=14.0):
    """站姿开过起伏路面：腿锁死（不做悬挂），轮子用同一个 LQR 跟踪速度，左右轮差动保持方向。只是演示，不算验收。"""
    K = wip_lqr('stand')
    sim = V2Sim(terrain='bumps'); obs = sim.reset(pose='stand')
    sim.start_recording(fps=30, camera='chase')
    st, x_ref, th, az, psi_max = {}, 0.0, [], [], 0.0
    for k in range(int(T/sim.dt_ctrl)):
        v_ref = min(v_max, acc*k*sim.dt_ctrl); x_ref += v_ref*sim.dt_ctrl
        s = sim.wip_state(obs); tw = float(-K@(s-np.array([x_ref, 0.0, v_ref, 0.0])))
        psi = sim.body_yaw(obs['imu_quat']); u = -(10.0*psi+3.0*obs['imu_gyro'][2])   # 方向保持：u > 0 向左转
        obs = sim.step(hold_pid(sim, 'stand', st), [tw/2-u/2, tw/2+u/2])
        th.append(abs(s[1])); az.append(obs['imu_acc'][2]); psi_max = max(psi_max, abs(psi))
        if abs(s[1]) > math.radians(45):
            break
    s = sim.wip_state(obs); az = np.array(az[int(3/sim.dt_ctrl):])
    row('bumps', f'起伏路面 {v_max} m/s：开出的距离', s[0], info=True, unit=' m')
    row('bumps', '起伏路面：最大倾角', math.degrees(max(th)), info=True, unit='°')
    row('bumps', '起伏路面：最大偏航角', math.degrees(psi_max), info=True, unit='°')
    row('bumps', '起伏路面：机身竖直加速度 RMS（腿锁死）', float(np.std(az)) if len(az) else float('nan'), info=True, unit=' m/s²')
    if sim._frames:
        print('  video:', sim.save_video(OUT/'bumps_drive.mp4'))


if __name__ == '__main__':
    print('MuJoCo', mujoco.__version__, '| NumPy', np.__version__)
    for name, fn in (('1 加载', t_load), ('2 几何', t_geometry), ('3 地形', t_terrains), ('4 静力矩', t_static),
                     ('5 吊挂摆动', t_swing), ('6 倒立发散', t_diverge), ('7 电机限幅', t_limits), ('8 平衡演示', t_balance),
                     ('9 起伏路面演示', t_bumps_drive)):
        run(name, fn)
    n_pass = sum(r['ok'] is True for r in ROWS); n_fail = sum(r['ok'] is False for r in ROWS)
    print(f'\n== 结果：{n_pass} 项通过，{n_fail} 项不通过')
    (OUT/'report.json').write_text(json.dumps(dict(mujoco=mujoco.__version__, rows=ROWS), ensure_ascii=False, indent=1, default=float), encoding='utf-8')
