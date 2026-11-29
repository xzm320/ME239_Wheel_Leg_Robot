"""V2 双模式轮腿机器人：几何/质量/关键姿态核对（纯 NumPy，可直接运行）
python geometry_check_v2.py            -> 打印核对表并写出同一文件夹里的 Robot_Parameters_V2.json

**本文件是全组参数的唯一来源。** 要改参数就改本文件开头的"输入"部分，再运行一次；
其他代码（CAD/build_robot_v2.py、MuJoCo 模型、各部分的控制器）都只读生成的 JSON。

单位：SI（m, kg, N, s）。机身坐标：x 向前、z 向上，原点为 BC 中点（机身几何中心）。
五连杆分支与 Previous/02_Kinematics/build_maps.py 相同（参考工作模式 + 下方装配分支）。
"""
import json, numpy as np
from pathlib import Path
g = 9.81
# ================= 输入 =================
# ---------------- V2 设计基线 ----------------
P = dict(
    body_length=0.38, body_width=0.30, body_height=0.12, wall=0.002,
    base_spacing=0.11,            # BC
    upper_length=0.19,            # BA = CD = L
    lower_length=0.24,            # AO = DO = l
    wheel_radius=0.30, tire_width=0.03,
    track=0.45,                   # 轮心距。已定碟形轮盘，保持 450（平轮盘会变成 0.50，K2 支撑裕度不够），见 O_STACK_MM
    qB_stand_deg=-135.0, qC_stand_deg=-45.0,
    d_flip=0.095,                 # 翻转/起摆时 O 在机身坐标中的位置 (0,-d_flip)
    d_hang=0.13,                  # 吊挂巡航时 O 的位置 (0,-d_hang)
    vmax=10.0,
)
# ---------------- 已定的设计决定（2026-11-28） ----------------
DECISIONS = dict(
    wheel_motor='AK80-9 V3.0 KV100',
    simulation='MuJoCo，完整 3D',
    tire='实心橡胶胎',
    lid='顶盖做承力面，贴橡胶垫',
    track='碟形轮盘，轮距保持 450 mm（平轮盘 500 mm 会让 K2 支撑裕度降到 1.8 cm）',
    joint_limits='按 joint_ranges_deg.model（实际用到的范围每边加 10°）',
    flip='按轨迹一次推上去，约 1 s（见 A3_Mode_Switching/code/flip_strategy_compare.py）',
)
# ---------------- 电机（厂家参数；缺的项见 source） ----------------
MOTORS = {
    'AK10-9 V3.0 KV60': dict(
        role='髋关节 ×4', rated=18.0, peak=53.0, rated_rpm=235, noload_rpm=320, rated_A=10.7, peak_A=31.9,
        gear=9, rotor_inertia_gcm2=1002, backdrive_Nm=0.8, backlash_deg=0.33, mass=0.94, size_mm='D98 x 61.7',
        source='CubeMars 产品参数表（AK10-9 V3.0 KV60）、RobotShop 页面；2026-11 查'),
    'AK80-9 V3.0 KV100': dict(
        role='轮子驱动 ×2', rated=9.0, peak=22.0, rated_rpm=390, noload_rpm=570, rated_A=12.0, peak_A=28.0,
        gear=9, rotor_inertia_gcm2=579, backdrive_Nm=0.51, backlash_deg=0.25, mass=0.49, size_mm='D98 x 38.5',
        source='CubeMars 产品参数表；转子惯量 579 g·cm²、背隙 15′ 取自代理商页面（CubeMars 页面上 607 g·cm² 为旧版本）；2026-11 查'),
}
HUB = {
    'AK80-9 V3.0 KV100 (V2 推荐)': dict(rated=9.0, peak=22.0, rpm=390, mass=0.49, rotor_I_reflected=579e-7*81),
    'ZLLG40ASM100 V1.0 (V1 原选)': dict(rated=2.0, peak=6.0, rpm=450, mass=1.50, rotor_I_reflected=0.001),
}
WHEEL_HUB = 'AK80-9 V3.0 KV100 (V2 推荐)'      # 已选定；ZL 只保留作对比
JOINT = dict(name='AK10-9 V3.0 KV60', rated=18.0, peak=53.0, rpm=235, mass=0.94)
# ---------------- 轮胎、顶盖、阻力 ----------------
TIRE = dict(type='实心橡胶胎', width=0.03, outer_radius=0.30, friction_nominal=0.8)
LID = dict(load_bearing=True, rubber_pad_thickness=0.003, friction_nominal=0.8)
RESIST = dict(Crr=0.015, CdA=0.15, air_density=1.225)        # 滚动阻力系数、风阻面积（估计值）
# ---------------- O 点轴向层叠（离机身中心面的距离 s，mm，左右对称） ----------------
O_STACK_MM = dict(
    body_wall=[148.0, 150.0], BA=[152.5, 167.5], CD=[172.5, 187.5], AO=[172.5, 187.5], DO=[192.5, 207.5],
    knee_pin_A=[149.5, 190.5], knee_pin_D=[169.5, 210.5],
    AK80_9=[210.0, 248.5], AK80_9_radius=49.0, output_flange_face=248.5,
    wheel_center_dished=225.0, wheel_center_flat=250.0,
    note='AK80-9 定子贴在 DO 外侧固接到 AO 的固定轴上，输出法兰朝外接轮盘。'
         '平轮盘直接贴在法兰上 -> 轮心距 500 mm；碟形轮盘向内偏 25 mm -> 保持 450 mm。'
         '连杆和膝关节离 O 点最远约 254 mm，轮辋内径约 288 mm，所以轮辋可以和连杆层轴向重叠。',
)
# ---------------- 仿真建议值（MuJoCo；常用值或理想化，A1 可按调试结果改） ----------------
SIM = dict(
    timestep=0.001, control_period=0.002, integrator='implicitfast', solver='Newton', iterations=50,
    wheel_geom='cylinder', condim=3,
    friction=dict(tire_ground=0.8, lid_pad_stair=0.8, metal_contact=0.3, robustness_range=[0.4, 0.9]),
    contact_solref=[0.02, 1.0], contact_solimp=[0.9, 0.95, 0.001],
    loop_closure='equality/connect 把 AO、DO 在 O 点连起来', loop_solref=[0.004, 1.0],
    rolling_friction_optional=0.0045,         # 若用 condim=6：滚动摩擦系数 = Crr × r（m）
    imu_noise_std=dict(gyro_rad_s=0.005, accel_m_s2=0.05),
    note='solref 0.02 时静止下沉约 g*0.02² ≈ 4 mm，接近实心胎的变形量；闭链约束取更硬的 0.004（须 ≥ 2×timestep）。',
)
JOINT_RANGE_MARGIN_DEG = 10.0      # 模型里的关节范围 = 所有动作实际用到的范围 ± 这个余量
TUBE_HALF_WIDTH = 0.0125           # 连杆方管半宽（与 build_robot_v2.py 一致），用于间隙检查
r, L, l, b = P['wheel_radius'], P['upper_length'], P['lower_length'], P['base_spacing']
Lb, Hb = P['body_length'], P['body_height']

# ---------------- 五连杆 ----------------
def cross(a, c): return a[0]*c[1]-a[1]*c[0]
def solve(O):
    O = np.asarray(O, float); B = np.array([-b/2, 0.]); C = np.array([b/2, 0.])
    rb, rc = np.linalg.norm(O-B), np.linalg.norm(O-C)
    if not (abs(L-l) < rb < L+l and abs(L-l) < rc < L+l): return None
    qb = np.arctan2(O[1], O[0]-B[0]) - np.arccos(np.clip((L*L+rb*rb-l*l)/(2*L*rb), -1, 1))
    qc = np.arctan2(O[1], O[0]-C[0]) + np.arccos(np.clip((L*L+rc*rc-l*l)/(2*L*rc), -1, 1))
    A = B+L*np.array([np.cos(qb), np.sin(qb)]); D = C+L*np.array([np.cos(qc), np.sin(qc)])
    if cross(D-A, O-(A+D)/2) > 1e-12: return None
    u, v = O-A, O-D; ep = lambda q: np.array([-np.sin(q), np.cos(q)])
    H = np.vstack([u, v]); K = np.diag([L*u@ep(qb), L*v@ep(qc)])
    J = np.linalg.solve(H, K); s = np.linalg.svd(J, compute_uv=False)
    return dict(B=B, C=C, A=A, D=D, O=O, qb=qb, qc=qc, J=J, cond=s[0]/s[1],
                h=abs(np.linalg.det(H))/l**2, k=min(abs(K[0, 0]), abs(K[1, 1]))/(L*l))
def fk(qb, qc):
    B = np.array([-b/2, 0.]); C = np.array([b/2, 0.])
    A = B+L*np.array([np.cos(qb), np.sin(qb)]); D = C+L*np.array([np.cos(qc), np.sin(qc)])
    v = D-A; d = np.linalg.norm(v)
    return (A+D)/2-np.sqrt(l*l-d*d/4)*np.array([-v[1], v[0]])/d

# ---------------- 质量预算 ----------------
ext = [('tire', 0.60*r/0.23, r-0.0035, r-0.0035),
       ('disc_2mm_Al', np.pi*((r-0.013)**2-0.054**2)*0.002*2700, 0.054, r-0.013),
       ('rim', 0.37*r/0.23, r-0.012, r-0.007), ('adapter', 0.10, 0.055, 0.080)]
m_ext = sum(m for _, m, _, _ in ext); I_ext = sum(m*(a*a+c*c)/2 for _, m, a, c in ext)
m_body = 8.18; m_up = 0.17*L/0.25; m_lo = 0.16*l/0.30
m_pend = m_body+4*m_up+4*m_lo          # 随定子一起绕轮轴转动的部分（机身+四根杆）
def masses(hub): return m_pend+2*(HUB[hub]['mass']+m_ext)

def pend_com(O, f):
    pts = [(m_body, np.zeros(2))]
    for _ in range(2):
        pts += [(m_up, (f['B']+f['A'])/2), (m_up, (f['C']+f['D'])/2), (m_lo, (f['A']+O)/2), (m_lo, (f['D']+O)/2)]
    return sum(m*p for m, p in pts)/sum(m for m, _ in pts)-O   # 相对轮轴，机身坐标

def joint_tau(f, gdir):
    """静力（虚功原理）：gdir 是重力在机身坐标里的单位方向。轮轴托住整个"摆"，每条腿在 O 点受力
    F_O = -m_pend*g*gdir/2；四根杆自身的重力按各自质心计入。返回 [tau_B, tau_C]。
    （2026-11-28 前的版本把杆重也算在 O 点上，站姿多算约 5%：6.93 vs 6.57 N·m。）"""
    gvec = g*np.asarray(gdir, float); FO = -m_pend*gvec/2
    q0 = np.array([f['qb'], f['qc']]); tau = -(f['J'].T@FO)
    def cents(q):
        Ox = fk(*q); ff_ = solve(Ox)
        return [(ff_['B']+ff_['A'])/2, (ff_['C']+ff_['D'])/2, (ff_['A']+Ox)/2, (ff_['D']+Ox)/2]
    eps = 1e-6
    for i in range(2):
        dq = np.zeros(2); dq[i] = eps
        for m, pa, pb in zip([m_up, m_up, m_lo, m_lo], cents(q0+dq), cents(q0-dq)):
            tau[i] -= m*gvec@((pa-pb)/(2*eps))
    return tau

I_body = m_body*(Lb**2+Hb**2)/12       # 机身按均质盒估计（含 4 个关节电机），等 CAD 质量属性替换
def pend_props(O, f):
    """"摆"（机身 + 四根杆）的质心到轮轴距离 d，以及绕自身质心的转动惯量 Ip（杆按细杆）。"""
    pts = [(m_body, np.zeros(2), I_body)]
    for _ in range(2):
        pts += [(m_up, (f['B']+f['A'])/2, m_up*L*L/12), (m_up, (f['C']+f['D'])/2, m_up*L*L/12),
                (m_lo, (f['A']+O)/2, m_lo*l*l/12), (m_lo, (f['D']+O)/2, m_lo*l*l/12)]
    M = sum(m for m, _, _ in pts); c = sum(m*p for m, p, _ in pts)/M
    return float(np.linalg.norm(c-O)), float(sum(I+m*np.sum((p-c)**2) for m, p, I in pts))

def motor_model(s):
    """简化电机模型：理想力矩源 + 限幅 + 转子折算惯量 + 库仑摩擦（≈反驱力矩）+ 转速-力矩包络（过额定点的直线）。"""
    w_nl = s['noload_rpm']*2*np.pi/60; t_eq = s['rated']/(1-s['rated_rpm']/s['noload_rpm'])
    return dict(armature_kgm2=s['rotor_inertia_gcm2']*1e-7*s['gear']**2, frictionloss_Nm=s['backdrive_Nm'],
                damping_Nms_per_rad=0.0, ctrl_limit_Nm=s['peak'], continuous_limit_Nm=s['rated'],
                speed_envelope=dict(tau_stall_equiv_Nm=t_eq, noload_rad_s=w_nl,
                                    formula='tau_max(w) = min(peak, tau_stall_equiv*(1-|w|/noload_rad_s))'))

out = dict(parameters=P, units='m, kg, N, s; deg for angles', decisions=DECISIONS,
           motors={k: dict(v, model=motor_model(v)) for k, v in MOTORS.items()},
           hub_options=HUB, wheel_hub=WHEEL_HUB, joint_motor=JOINT, tire=TIRE, lid=LID, resistance=RESIST,
           o_stack_mm=O_STACK_MM, sim=SIM)
Os = fk(np.radians(P['qB_stand_deg']), np.radians(P['qC_stand_deg'])); fs = solve(Os)
Of = np.array([0, -P['d_flip']]); ff = solve(Of)
Oh = np.array([0, -P['d_hang']]); fh = solve(Oh)
cs, cf, ch = pend_com(Os, fs), pend_com(Of, ff), pend_com(Oh, fh)
W_leg = m_pend*g/2
out['mass_budget_kg'] = dict(body_incl_4_joint_motors=m_body, upper_link_each=m_up, lower_link_each=m_lo,
                             wheel_external_each=m_ext, wheel_external_parts={n: m for n, m, _, _ in ext},
                             pendulum_part=m_pend, total_by_hub={h: masses(h) for h in HUB})
out['wheel_external_parts'] = {n: dict(mass=m, r_in=a, r_out=c) for n, m, a, c in ext}
out['wheel_spin_inertia_kgm2'] = {h: I_ext+HUB[h]['rotor_I_reflected'] for h in HUB}
flip_tau = max(np.abs(joint_tau(ff, [np.sin(a), -np.cos(a)])).max() for a in np.linspace(0, np.pi, 181))
out['poses'] = {
  'standing_inverted': dict(O_body=Os.tolist(), hip_height=r-Os[1], cond=fs['cond'],
                            pend_com_from_axle=float(np.linalg.norm(cs)), joint_tau=joint_tau(fs, [0, -1]).tolist(),
                            stroke_cond={f'{dz:+.2f}': solve(Os+[0, dz])['cond'] for dz in (-0.06, -0.03, 0.03, 0.06)}),
  'compact_flip': dict(O_body=Of.tolist(), qB_deg=float(np.degrees(ff['qb'])), qC_deg=float(np.degrees(ff['qc'])), cond=ff['cond'],
                       pend_com_from_axle=float(np.linalg.norm(cf)),
                       joint_tau_gravity_sideways=joint_tau(ff, [-1, 0]).tolist(),
                       joint_tau_max_during_slow_flip=float(flip_tau)),
  'hanging': dict(O_body=Oh.tolist(), body_upside_down=True, qB_deg=float(np.degrees(fh['qb'])), qC_deg=float(np.degrees(fh['qc'])),
                  cond=fh['cond'], ground_clearance=r-P['d_hang']-Hb/2, pend_com_from_axle=float(np.linalg.norm(ch)),
                  joint_tau=joint_tau(fh, [0, 1]).tolist()),
}
_Olow = np.array([0, -0.17]); out['poses']['hanging']['joint_tau_if_O_at_minus_170mm'] = joint_tau(solve(_Olow), [0, 1]).tolist()
# 给控制用的简化模型（轮式倒立摆）参数：wip_model.py 直接读这一节
hw = HUB[WHEEL_HUB]; m_w2 = 2*(hw['mass']+m_ext); I_w2 = 2*(I_ext+hw['rotor_I_reflected']); a_eff = m_w2+I_w2/r**2+m_pend
out['wip'] = dict(note='两轮合计；摆 = 机身 + 四根杆；d、Ip 由质量分布算出（机身按均质盒），等 CAD 质量属性替换',
                  r=r, m_p=m_pend, m_w=m_w2, I_w=I_w2, poses={})
for name, (O_, f_) in {'stand': (Os, fs), 'compact': (Of, ff), 'hang': (Oh, fh)}.items():
    d_, Ip_ = pend_props(O_, f_); J_ = Ip_+m_pend*d_*d_
    out['wip']['poses'][name] = dict(d=d_, Ip=Ip_,
        natural_rate_per_s=float(np.sqrt(m_pend*g*d_/(J_-(m_pend*d_)**2/a_eff))),     # 倒立：发散速率；吊挂：角频率
        natural_rate_fixed_axle_per_s=float(np.sqrt(m_pend*g*d_/J_)))
# 翻转扫掠包络：机身四角、关节电机外壳(D98)、肘点轴承凸台(R20)
env = [np.array([sx*Lb/2, sz*Hb/2]) for sx in (-1, 1) for sz in (-1, 1)]
for Q, rad in [(ff['B'], 0.049), (ff['C'], 0.049), (ff['A'], 0.020), (ff['D'], 0.020)]:
    env += [Q+rad*np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2*np.pi, 36, endpoint=False)]
Rmax = max(np.linalg.norm(p-Of) for p in env)
out['flip_envelope'] = dict(max_radius_about_axle=Rmax, wheel_radius=r, clearance=r-Rmax)
# 质心高度与侧翻（仅作参考，高速过弯暂不考虑）
for name, c in [('standing_inverted', cs), ('hanging', ch)]:
    hub = list(HUB)[0]; mt = masses(hub); zc = r+(np.linalg.norm(c) if name.startswith('stand') else -np.linalg.norm(c))
    z = (2*(HUB[hub]['mass']+m_ext)*r+m_pend*zc)/mt
    out['poses'][name].update(com_height=z, rollover_lat_acc=g*P['track']/2/z)

# ---------------- 楼梯关键帧（机身倒置趴在台阶上） ----------------
Q_USED = []                                   # 所有动作实际用到的 (qB, qC)，单位 deg
def dist_to_stair(p, h, T):
    """世界坐标点到台阶实体的距离（在实体内为负）。台阶：x<0 地面 z=0；0≤x<T 第一级 z=h；x≥T 第二级 z=2h。"""
    best = 9.0
    for x0, x1, z0, z1 in [(-9, 9, -9, 0), (0, T, -9, h), (T, 9, -9, 2*h)]:
        dx = max(x0-p[0], 0, p[0]-x1); dz = max(z0-p[1], 0, p[1]-z1)
        d = -min(p[0]-x0, x1-p[0], p[1]-z0, z1-p[1]) if dx == 0 and dz == 0 else np.hypot(dx, dz)
        best = min(best, d)
    return best
def seg_dist(p, q, a, c):
    """平面上两条线段的最短距离（相交为 0）。"""
    def pt(x, a_, b_):
        t = np.clip(np.dot(x-a_, b_-a_)/np.dot(b_-a_, b_-a_), 0, 1); return np.linalg.norm(x-(a_+t*(b_-a_)))
    r_, s_ = q-p, c-a; den = cross(r_, s_)
    if abs(den) > 1e-12:
        t = cross(a-p, s_)/den; u = cross(a-p, r_)/den
        if 0 <= t <= 1 and 0 <= u <= 1: return 0.0
    return min(pt(p, a, c), pt(q, a, c), pt(a, p, q), pt(c, p, q))
def stair(h, T):
    sn = np.sqrt(r*r-(r-h)**2); xb = T-Lb/2-0.01; zb = h+Hb/2
    frames = []
    back = 0.06                                                # 先后退 6 cm，给机身抬升留空间
    axb = np.array([-sn-back, r]); ax0 = np.array([-sn, r])    # ax0: 轮子顶住第 n+1 级台阶边沿
    zr = h+Hb/2+0.02                                           # 机身底面高出台阶面 2 cm
    Oa, Ob = np.array([0, -P['d_hang']]), np.array([0.12, zr-r])
    for t in np.linspace(0, 1, 9):                             # K1a 斜向抬起（机身仍在踢面后方）
        Orel = Oa+t*(Ob-Oa); frames.append(('K1a 斜向抬起机身', axb+Orel, axb))
    for t in np.linspace(0, 1, 12):                            # K1b 向前滚 6 cm + 机身前伸
        ax = axb+t*(ax0-axb); hx = (axb[0]+0.12)+t*(xb-(axb[0]+0.12))
        frames.append(('K1b 机身前送', np.array([hx, zr]), ax))
    for z in np.linspace(zr, zb, 4): frames.append(('K1c 放下机身', np.array([xb, z]), ax0))
    phi0 = np.arctan2(r-h, -sn)
    for p in np.linspace(phi0, np.pi/2, 25): frames.append(('K2/K3 轮子翻过边沿', np.array([xb, zb]), np.array([r*np.cos(p), h+r*np.sin(p)])))
    ax1 = np.array([max(T-sn, 0.0), h+r])
    for x in np.linspace(0, ax1[0], 4): frames.append(('K2/K3 轮子落在上一级', np.array([xb, zb]), np.array([x, h+r])))
    for t in np.linspace(0, 1, 6): frames.append(('K4 收成吊挂', np.array([xb+t*(ax1[0]-xb), zb+t*(ax1[1]-P['d_hang']-zb)]), ax1))
    res = dict(riser=h, tread=T, nose_contact_ahead_of_axle=sn, wheel_room_on_tread=T-sn, phases={})
    for name, hip, axle in frames:
        Orel = hip-axle                     # 机身倒置: 机身坐标 = -(世界坐标的 hip->axle) = hip-axle
        f = solve(Orel); ph = res['phases'].setdefault(name, dict(reachable=True, max_cond=0.0, max_hub_moment_Nm=0.0,
                                                                  min_link_stair_clearance=9.0, min_AO_CD_gap=9.0))
        if f is None: ph['reachable'] = False; continue
        Q_USED.append((np.degrees(f['qb']), np.degrees(f['qc'])))
        W = lambda p: hip-p                 # 机身坐标 -> 世界坐标（倒置）
        for p_, q_ in [(f['B'], f['A']), (f['C'], f['D']), (f['A'], Orel), (f['D'], Orel)]:
            ph['min_link_stair_clearance'] = min(ph['min_link_stair_clearance'],
                min(dist_to_stair(W(p_+t*(q_-p_)), h, T) for t in np.linspace(0, 1, 30))-TUBE_HALF_WIDTH)
        ph['min_AO_CD_gap'] = min(ph['min_AO_CD_gap'], seg_dist(f['A'], Orel, f['C'], f['D'])-2*TUBE_HALF_WIDTH)
        ph['max_cond'] = max(ph['max_cond'], f['cond'])
        if name.startswith('K1a'): ph['min_front_gap_to_riser'] = min(ph.get('min_front_gap_to_riser', 9), -(hip[0]+Lb/2))
        if name in ('K1a 斜向抬起机身', 'K1b 机身前送', 'K4 收成吊挂'):
            # 机身完全悬空时：轮毂总力矩 = (机身+杆) 重量 x 质心到轮轴竖线的水平距离
            c = -pend_com(Orel, f)          # 机身倒置，机身坐标 -> 世界坐标取反
            # 机身越过台阶边沿 x>0 一半以上后由台阶承托，悬空部分按线性折减（粗估）
            share = 1.0 if hip[0] < 0 else 0.0    # 保守：机身中心越过台阶边沿前，全部由腿和轮毂托住
            ph['max_hub_moment_Nm'] = max(ph['max_hub_moment_Nm'], m_pend*g*abs(c[0])*share)
    return res
out['stairs'] = [stair(h, T) for h, T in [(0.15, 0.30), (0.17, 0.28), (0.18, 0.26)]]
# 轮毂力矩约束
lim = {}
for hname, hp in HUB.items():
    lim[hname] = dict(max_com_offset_rated=2*hp['rated']/(m_pend*g), max_com_offset_peak=2*hp['peak']/(m_pend*g),
                      rpm_at_vmax=P['vmax']/(2*np.pi*r)*60,
                      cruise_torque_vmax=(0.015*masses(hname)*g/2+0.5*1.225*0.15*P['vmax']**2/2)*r,
                      swing_gravity_torque_total=m_pend*g*float(np.linalg.norm(cf)))
out['hub_moment_limits'] = lim
# 关节范围：站姿 ±60 mm 行程 + 翻转/吊挂 + 两种台阶的全部关键帧
for dz in np.linspace(-0.06, 0.06, 13): f_ = solve(Os+[0, dz]); Q_USED.append((np.degrees(f_['qb']), np.degrees(f_['qc'])))
for d_ in np.linspace(P['d_flip'], P['d_hang'], 5): f_ = solve([0, -d_]); Q_USED.append((np.degrees(f_['qb']), np.degrees(f_['qc'])))
_Q = np.array(Q_USED); mg = JOINT_RANGE_MARGIN_DEG
out['joint_ranges_deg'] = dict(
    used=dict(qB=[float(_Q[:, 0].min()), float(_Q[:, 0].max())], qC=[float(_Q[:, 1].min()), float(_Q[:, 1].max())]),
    margin=mg,
    model=dict(qB=[float(_Q[:, 0].min()-mg), float(_Q[:, 0].max()+mg)], qC=[float(_Q[:, 1].min()-mg), float(_Q[:, 1].max()+mg)]),
    note='used = 所有动作实际用到的范围；model = 写进 MuJoCo 和机械限位的范围（每边加余量）')
_dc, _Ipc = pend_props(Of, ff); _Jc = _Ipc+m_pend*_dc**2
_w_bot = np.sqrt(4*m_pend*g*_dc/_Jc)          # 能量法起摆：经过最低点时要有这么快才能翻到顶（固定轴近似）
out['swing'] = dict(energy_to_invert_J=m_pend*g*2*float(np.linalg.norm(cf)),
                    hanging_small_swing_Hz=dict(
                        wheels_free=out['wip']['poses']['hang']['natural_rate_per_s']/(2*np.pi),
                        wheels_locked=out['wip']['poses']['hang']['natural_rate_fixed_axle_per_s']/(2*np.pi),
                        note='轮子自由滚动 / 锁死两种情况；2026-11-28 前写的 1.42 Hz 是单摆近似，不对'),
                    stand_open_loop_divergence_per_s=out['wip']['poses']['stand']['natural_rate_per_s'],
                    energy_swing_bottom=dict(omega_rad_s=float(_w_bot),
                        joint_tau_est_Nm=float(abs(joint_tau(ff, [0, -1])[0])*(g+_w_bot**2*_dc)/g),
                        note='高速荡上去时，最低点的重力 + 离心力全部沿机身竖直方向，正是收腿姿态杠杆最差的方向'))
def conv(o):
    if isinstance(o, dict): return {k: conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [conv(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    return o
out = conv(out)
(Path(__file__).resolve().parent/'Robot_Parameters_V2.json').write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
if __name__ == '__main__':
    print(json.dumps(out, indent=1, ensure_ascii=False))
