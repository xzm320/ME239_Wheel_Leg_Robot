"""根据 ../Robot_Parameters_V2.json 生成 V2 机器人的 MuJoCo 模型。

python build_mjcf.py      -> 在本文件夹写出 4 个场景：
    v2_flat.xml            平地
    v2_bumps.xml           随机起伏路面（高度数据在 bumps.bin）
    v2_stairs_170_280.xml  5 级台阶，踢面 170 / 踏面 280 mm（设计工况）
    v2_stairs_150_300.xml  5 级台阶，踢面 150 / 踏面 300 mm

模型要点
- 机身是自由浮动的刚体；每侧一个闭链五连杆：BA、CD 由关节电机驱动，AO、DO 在 O 点用 equality/connect 连起来。
- 轮子装在 AO 的 O 点上（AK80-9 的定子固定在 AO 上），轮子驱动力矩作用在 AO 和轮子之间。
- 质量、惯量、电机参数、仿真设置都从 JSON 读，和 geometry_check_v2.py 用的是同一套数。
- 坐标：世界 X 向前、Y 向左、Z 向上。关节角 q_B、q_C 从机身 +x 量起，绕 -Y 为正（从 -Y 方向看逆时针），
  和 geometry_check_v2.py 一致。轮子转角绕 +Y 为正，也就是向前滚为正；轮子力矩为正时车向前加速。
- 模型的参考构型（qpos0）就是站姿，关节用 ref 记下站姿角度，所以关节读数直接等于绝对的 q_B、q_C。

其他代码不要直接读这些 XML，统一用 ../v2sim.py。
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
JSON_PATH = HERE.parent/'Robot_Parameters_V2.json'
TERRAINS = ('flat', 'bumps', 'stairs_170_280', 'stairs_150_300')
STAIRS = {'stairs_170_280': (0.17, 0.28), 'stairs_150_300': (0.15, 0.30)}
STAIR_X0, STAIR_N, STAIR_LANDING, STAIR_HALF_W = 1.0, 5, 3.0, 1.0   # 第一级踢面的位置、级数、顶层平台长度、半宽
BUMPS = dict(seed=239, res=0.02, x0=-2.0, x1=18.0, y_half=1.5, amp=0.05, flat_until=0.8, ramp=1.2)
# amp = 峰值 ±5 cm（悬挂行程 ±60 mm）；最大坡度约 0.15，路面最小弯曲半径约 0.9 m（大于轮子半径，轮子能贴着走）

# 侧向布置（m，离机身中心面的距离），来自 JSON 的 o_stack_mm
def lateral(P):
    s = P['o_stack_mm']; mid = lambda k: (s[k][0]+s[k][1])/2000
    return dict(BA=mid('BA'), CD=mid('CD'), AO=mid('AO'), DO=mid('DO'), AK=mid('AK80_9'),
                wheel=s['wheel_center_dished']/1000, ak_r=s['AK80_9_radius']/1000,
                ak_half=(s['AK80_9'][1]-s['AK80_9'][0])/2000, layer_half=(s['BA'][1]-s['BA'][0])/2000)


def load_params(path=JSON_PATH):
    return json.loads(Path(path).read_text(encoding='utf-8'))


# ---------------- 五连杆（机身坐标 x-z 平面） ----------------
class FiveBar:
    def __init__(self, P):
        p = P['parameters']
        self.b, self.L, self.l, self.r = p['base_spacing'], p['upper_length'], p['lower_length'], p['wheel_radius']
        mb = P['mass_budget_kg']
        self.m_body, self.m_up, self.m_lo = mb['body_incl_4_joint_motors'], mb['upper_link_each'], mb['lower_link_each']
        self.m_pend = self.m_body+4*self.m_up+4*self.m_lo
        self.B = np.array([-self.b/2, 0.0]); self.C = np.array([self.b/2, 0.0])

    def ik(self, O):
        """O（机身坐标）-> (q_B, q_C)，和 geometry_check_v2.solve 同一个分支。"""
        O = np.asarray(O, float); L, l = self.L, self.l
        rb, rc = np.linalg.norm(O-self.B), np.linalg.norm(O-self.C)
        if not (abs(L-l) < rb < L+l and abs(L-l) < rc < L+l):
            raise ValueError(f'O={O} 不可达')
        qb = math.atan2(O[1], O[0]-self.B[0])-math.acos(np.clip((L*L+rb*rb-l*l)/(2*L*rb), -1, 1))
        qc = math.atan2(O[1], O[0]-self.C[0])+math.acos(np.clip((L*L+rc*rc-l*l)/(2*L*rc), -1, 1))
        return qb, qc

    def points(self, qb, qc):
        """(q_B, q_C) -> A, D, O（机身坐标）。"""
        e = lambda a: np.array([math.cos(a), math.sin(a)])
        A = self.B+self.L*e(qb); D = self.C+self.L*e(qc)
        v = D-A; d = np.linalg.norm(v)
        O = (A+D)/2-math.sqrt(max(self.l**2-d*d/4, 0.0))*np.array([-v[1], v[0]])/d
        return A, D, O

    def passive(self, qb, qc):
        """被动关节 A、D 的相对角（AO 相对 BA、DO 相对 CD），以及 AO 的绝对角。"""
        A, D, O = self.points(qb, qc)
        phi_ao = math.atan2(O[1]-A[1], O[0]-A[0]); phi_do = math.atan2(O[1]-D[1], O[0]-D[0])
        return wrap(phi_ao-qb), wrap(phi_do-qc), phi_ao

    def pend_com(self, q4):
        """摆（机身 + 8 根杆）的质心和两侧 O 点的平均值，机身坐标。q4 = [qB_L, qC_L, qB_R, qC_R]。"""
        num = np.zeros(2); Os = []
        for qb, qc in ((q4[0], q4[1]), (q4[2], q4[3])):
            A, D, O = self.points(qb, qc); Os.append(O)
            num += self.m_up*((self.B+A)/2+(self.C+D)/2)+self.m_lo*((A+O)/2+(D+O)/2)
        return num/self.m_pend, (Os[0]+Os[1])/2


def wrap(a):
    return (a+math.pi) % (2*math.pi)-math.pi


def quat_minus_y(a):
    """绕 -Y 转 a（x 转向 z 为正）的四元数 (w, x, y, z)。"""
    return (math.cos(a/2), 0.0, -math.sin(a/2), 0.0)


def pose_table(P, fb=None):
    """三个关键姿态：O 点（机身坐标）、机身俯仰 theta_b（绕 -Y；吊挂 = pi）、关节角。"""
    fb = fb or FiveBar(P); p = P['parameters']
    Os = fb.points(math.radians(p['qB_stand_deg']), math.radians(p['qC_stand_deg']))[2]
    out = {}
    for name, O, thb in (('stand', Os, 0.0), ('compact', (0.0, -p['d_flip']), 0.0), ('hang', (0.0, -p['d_hang']), math.pi)):
        qb, qc = fb.ik(O); ra, rd, _ = fb.passive(qb, qc)
        out[name] = dict(O=np.asarray(O, float), theta_b=thb, qB=qb, qC=qc, relA=ra, relD=rd)
    return out


# ---------------- XML ----------------
def f(*v):
    return ' '.join(f'{x:.9g}' for x in v)


def look_xyaxes(pos, target=(0, 0, 0)):
    fwd = np.asarray(target, float)-np.asarray(pos, float); fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right); up = np.cross(right, fwd)
    return f(*right, *up)


def robot_parts(P):
    """返回 (default, worldbody 里的机器人, actuator, sensor, equality, keyframe 的机器人部分)。"""
    fb = FiveBar(P); lat = lateral(P); poses = pose_table(P, fb); st = poses['stand']
    p, mb, sim = P['parameters'], P['mass_budget_kg'], P['sim']
    mot = P['motors']; jm = mot[P['joint_motor']['name']]; wm = mot[P['wheel_hub'].split(' (')[0]]
    jmm, wmm = jm['model'], wm['model']
    L, l, r, b = fb.L, fb.l, fb.r, fb.b
    Lb, Wb, Hb = p['body_length'], p['body_width'], p['body_height']
    tw = p['tire_width']; pad = P['lid']['rubber_pad_thickness']; tube = 0.0125
    fr = sim['friction']; sref, simp = sim['contact_solref'], sim['contact_solimp']
    rng_ = P['joint_ranges_deg']['model']
    rB = [math.radians(v) for v in rng_['qB']]; rC = [math.radians(v) for v in rng_['qC']]
    m_ext = mb['wheel_external_each']; I_ext = P['wheel_spin_inertia_kgm2'][P['wheel_hub']]-wmm['armature_kgm2']
    I_wt = I_ext/2+m_ext*tw*tw/12          # 轮子绕横轴：薄盘 I/2 + 宽度项（保证满足 A + B >= C）
    m_ak = wm['mass']; ak_r, ak_h = lat['ak_r'], lat['ak_half']
    I_ak_ax, I_ak_tr = m_ak*ak_r**2/2, m_ak*(3*ak_r**2+(2*ak_h)**2)/12
    rod = lambda m, ln: f(1e-6, m*ln*ln/12, m*ln*ln/12)
    Ib = (mb['body_incl_4_joint_motors']*(Wb**2+Hb**2)/12, mb['body_incl_4_joint_motors']*(Lb**2+Hb**2)/12,
          mb['body_incl_4_joint_motors']*(Lb**2+Wb**2)/12)
    z0 = r-st['O'][1]

    default = f'''
  <default>
    <geom contype="2" conaffinity="1" condim="{sim['condim']}" friction="{f(fr['metal_contact'], 0.005, 0.0001)}"
          solref="{f(*sref)}" solimp="{f(*simp)}" rgba="0.62 0.64 0.68 1"/>
    <joint damping="0" armature="0"/>
    <site group="3" rgba="1 0.2 0.2 1"/>
    <default class="terrain"><geom contype="1" conaffinity="2" friction="{f(fr['metal_contact'], 0.005, 0.0001)}" rgba="0.78 0.80 0.82 1"/></default>
    <default class="visual"><geom contype="0" conaffinity="0" group="1"/></default>
    <default class="link"><geom type="box" rgba="0.80 0.55 0.20 1"/></default>
    <default class="tire"><geom type="cylinder" friction="{f(fr['tire_ground'], 0.005, 0.0001)}" rgba="0.12 0.12 0.12 1"/></default>
    <default class="pad"><geom type="box" friction="{f(fr['lid_pad_stair'], 0.005, 0.0001)}" rgba="0.15 0.15 0.15 1"/></default>
    <default class="hip"><joint axis="0 -1 0" armature="{jmm['armature_kgm2']:.9g}" frictionloss="{jmm['frictionloss_Nm']:.9g}" damping="{jmm['damping_Nms_per_rad']:.9g}"/></default>
    <default class="passive"><joint axis="0 -1 0"/></default>
    <default class="wheel"><joint axis="0 1 0" armature="{wmm['armature_kgm2']:.9g}" frictionloss="{wmm['frictionloss_Nm']:.9g}" damping="{wmm['damping_Nms_per_rad']:.9g}"/></default>
  </default>'''

    # 轮子的显示：黑色胎圈（一圈胶囊体）+ 半透明轮盘 + 两根辐条（黄色那根用来看转动）。
    # 接触用的是隐藏的整块圆柱 tire_L/R（group 3，查看器里勾选 group 3 可以看到）。
    rm, nseg = r-0.0125, 32
    ring = ''.join(
        f'\n            <geom class="visual" type="capsule" size="0.0125" fromto="{f(rm*math.cos(2*math.pi*i/nseg), 0, rm*math.sin(2*math.pi*i/nseg), rm*math.cos(2*math.pi*(i+1)/nseg), 0, rm*math.sin(2*math.pi*(i+1)/nseg))}" rgba="0.10 0.10 0.10 1"/>'
        for i in range(nseg))
    wheel_visual = (ring+f'\n            <geom class="visual" type="cylinder" size="{f(r-0.025, 0.0015)}" zaxis="0 1 0" rgba="0.70 0.74 0.80 0.22"/>'
                    f'\n            <geom class="visual" type="box" size="{f(r-0.025, 0.004, 0.010)}" rgba="0.95 0.80 0.15 1"/>'
                    f'\n            <geom class="visual" type="box" size="{f(0.010, 0.004, r-0.025)}" rgba="0.55 0.58 0.62 1"/>')

    def leg(side, s):
        S = side
        return f'''
      <body name="BA_{S}" pos="{f(-b/2, s*lat['BA'], 0)}" quat="{f(*quat_minus_y(st['qB']))}">
        <joint name="qB_{S}" class="hip" ref="{st['qB']:.12g}" range="{f(*rB)}"/>
        <inertial pos="{f(L/2, 0, 0)}" mass="{mb['upper_link_each']:.9g}" diaginertia="{rod(mb['upper_link_each'], L)}"/>
        <geom name="BA_{S}" class="link" pos="{f(L/2, 0, 0)}" size="{f(L/2, lat['layer_half'], tube)}"/>
        <body name="AO_{S}" pos="{f(L, s*(lat['AO']-lat['BA']), 0)}" quat="{f(*quat_minus_y(st['relA']))}">
          <joint name="A_{S}" class="passive" ref="{st['relA']:.12g}"/>
          <inertial pos="{f(l/2, 0, 0)}" mass="{mb['lower_link_each']:.9g}" diaginertia="{rod(mb['lower_link_each'], l)}"/>
          <geom name="AO_{S}" class="link" pos="{f(l/2, 0, 0)}" size="{f(l/2, lat['layer_half'], tube)}"/>
          <site name="O_AO_{S}" pos="{f(l, 0, 0)}" size="0.006"/>
          <body name="AK80_{S}" pos="{f(l, s*(lat['AK']-lat['AO']), 0)}">
            <inertial pos="0 0 0" mass="{m_ak:.9g}" diaginertia="{f(I_ak_tr, I_ak_ax, I_ak_tr)}"/>
            <geom class="visual" type="cylinder" size="{f(ak_r, ak_h)}" zaxis="0 1 0" rgba="0.55 0.75 0.95 1"/>
          </body>
          <body name="wheel_{S}" pos="{f(l, s*(lat['wheel']-lat['AO']), 0)}">
            <joint name="wheel_{S}" class="wheel"/>
            <inertial pos="0 0 0" mass="{m_ext:.9g}" diaginertia="{f(I_wt, I_ext, I_wt)}"/>
            <geom name="tire_{S}" class="tire" size="{f(r, tw/2)}" zaxis="0 1 0" group="3"/>{wheel_visual}
          </body>
        </body>
      </body>
      <body name="CD_{S}" pos="{f(b/2, s*lat['CD'], 0)}" quat="{f(*quat_minus_y(st['qC']))}">
        <joint name="qC_{S}" class="hip" ref="{st['qC']:.12g}" range="{f(*rC)}"/>
        <inertial pos="{f(L/2, 0, 0)}" mass="{mb['upper_link_each']:.9g}" diaginertia="{rod(mb['upper_link_each'], L)}"/>
        <geom name="CD_{S}" class="link" pos="{f(L/2, 0, 0)}" size="{f(L/2, lat['layer_half'], tube)}"/>
        <body name="DO_{S}" pos="{f(L, s*(lat['DO']-lat['CD']), 0)}" quat="{f(*quat_minus_y(st['relD']))}">
          <joint name="D_{S}" class="passive" ref="{st['relD']:.12g}"/>
          <inertial pos="{f(l/2, 0, 0)}" mass="{mb['lower_link_each']:.9g}" diaginertia="{rod(mb['lower_link_each'], l)}"/>
          <geom name="DO_{S}" class="link" pos="{f(l/2, 0, 0)}" size="{f(l/2, lat['layer_half'], tube)}"/>
          <site name="O_DO_{S}" pos="{f(l, 0, 0)}" size="0.006"/>
        </body>
      </body>'''

    housings = ''.join(
        f'\n      <geom class="visual" type="cylinder" pos="{f(x, s*(Wb/2-0.031-0.002), 0)}" size="0.049 0.0309" zaxis="0 1 0" rgba="0.25 0.25 0.28 1"/>'
        for x in (-b/2, b/2) for s in (1, -1))
    worldbody = f'''
    <body name="torso" pos="{f(0, 0, z0)}">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="{mb['body_incl_4_joint_motors']:.9g}" diaginertia="{f(*Ib)}"/>
      <geom name="body_box" type="box" size="{f(Lb/2, Wb/2, Hb/2)}" rgba="0.35 0.45 0.60 0.55"/>
      <geom name="lid_pad" class="pad" pos="{f(0, 0, Hb/2+pad/2)}" size="{f(Lb/2, Wb/2, pad/2)}"/>
      <geom class="visual" type="box" pos="{f(Lb/2-0.01, 0, 0)}" size="0.01 0.04 0.02" rgba="0.9 0.2 0.2 1"/>{housings}
      <site name="imu" pos="0 0 0" size="0.01"/>
      <camera name="side" mode="trackcom" pos="0 -2.0 0.35" xyaxes="{look_xyaxes((0, -2.0, 0.35), (0, 0, -0.1))}"/>
      <camera name="iso" mode="trackcom" pos="1.05 -1.35 0.62" xyaxes="{look_xyaxes((1.05, -1.35, 0.62), (0, 0, -0.12))}"/>
      <camera name="front" mode="trackcom" pos="1.9 0 0.35" xyaxes="{look_xyaxes((1.9, 0, 0.35), (0, 0, -0.1))}"/>
      <camera name="chase" mode="trackcom" pos="-1.6 -1.6 0.9" xyaxes="{look_xyaxes((-1.6, -1.6, 0.9), (0.6, 0, -0.2))}"/>{leg('L', 1)}{leg('R', -1)}
    </body>'''

    jpk, wpk = jm['peak'], wm['peak']
    actuator = f'''
  <actuator>
    <motor name="hip_L_B" joint="qB_L" ctrlrange="{f(-jpk, jpk)}"/>
    <motor name="hip_L_C" joint="qC_L" ctrlrange="{f(-jpk, jpk)}"/>
    <motor name="hip_R_B" joint="qB_R" ctrlrange="{f(-jpk, jpk)}"/>
    <motor name="hip_R_C" joint="qC_R" ctrlrange="{f(-jpk, jpk)}"/>
    <motor name="wheel_L" joint="wheel_L" ctrlrange="{f(-wpk, wpk)}"/>
    <motor name="wheel_R" joint="wheel_R" ctrlrange="{f(-wpk, wpk)}"/>
  </actuator>'''
    sensor = '''
  <sensor>
    <framequat name="imu_quat" objtype="site" objname="imu"/>
    <gyro name="imu_gyro" site="imu"/>
    <accelerometer name="imu_acc" site="imu"/>
  </sensor>'''
    lr = sim['loop_solref']
    equality = f'''
  <equality>
    <connect name="loop_L" body1="DO_L" body2="AO_L" anchor="{f(l, 0, 0)}" solref="{f(*lr)}"/>
    <connect name="loop_R" body1="DO_R" body2="AO_R" anchor="{f(l, 0, 0)}" solref="{f(*lr)}"/>
    <connect name="axle_pin_L" body1="wheel_L" anchor="0 0 0" solref="{f(*lr)}" active="false"/>
    <connect name="axle_pin_R" body1="wheel_R" anchor="0 0 0" solref="{f(*lr)}" active="false"/>
  </equality>'''

    keys = []
    for name, ps in poses.items():
        R = np.array([[math.cos(ps['theta_b']), -math.sin(ps['theta_b'])], [math.sin(ps['theta_b']), math.cos(ps['theta_b'])]])
        Ow = R@ps['O']; px, pz = -Ow[0], r-Ow[1]
        side = [ps['qB'], ps['relA'], 0.0, ps['qC'], ps['relD']]
        keys.append(f'    <key name="{name}" qpos="{f(px, 0, pz, *quat_minus_y(ps["theta_b"]), *side, *side)}"/>')
    keyframe = '\n  <keyframe>\n'+'\n'.join(keys)+'\n  </keyframe>'
    return default, worldbody, actuator, sensor, equality, keyframe


def make_bumps(path, seed, res, x0, x1, y_half, amp, flat_until, ramp):
    """随机起伏路面：40 个不同方向的正弦波叠加，波长 0.4–3 m，峰值 ±amp；x < flat_until 是平地，再用 ramp 米渐入。"""
    rng = np.random.default_rng(seed)
    xs = np.arange(x0, x1+res/2, res); ys = np.arange(-y_half, y_half+res/2, res)
    X, Y = np.meshgrid(xs, ys)                          # 行 = y，列 = x
    h = np.zeros_like(X)
    for _ in range(40):
        lam = rng.uniform(0.4, 3.0); ang = rng.uniform(-math.pi/3, math.pi/3); ph = rng.uniform(0, 2*math.pi)
        k = 2*math.pi/lam
        h += rng.normal()*math.sqrt(lam)*np.sin(k*math.cos(ang)*X+k*math.sin(ang)*Y+ph)
    h *= amp/np.abs(h).max()
    w = np.clip((X-flat_until)/ramp, 0, 1); h *= w*w*(3-2*w)
    hmin, hmax = float(h.min()), float(h.max())
    data = ((h-hmin)/(hmax-hmin)).astype('<f4')
    with open(path, 'wb') as fh:
        np.array(data.shape, dtype='<i4').tofile(fh); data.tofile(fh)
    return hmin, hmax, (x0+x1)/2, (x1-x0)/2, y_half


def scene_xml(P, terrain):
    default, robot, actuator, sensor, equality, keyframe = robot_parts(P)
    sim = P['sim']
    asset_extra, terrain_geoms = '', ''
    if terrain == 'flat':
        terrain_geoms = '\n    <geom name="floor" class="terrain" type="plane" size="0 0 0.05" material="grid"/>'
    elif terrain == 'bumps':
        hmin, hmax, xc, rx, ry = make_bumps(HERE/'bumps.bin', **BUMPS)
        asset_extra = f'\n    <hfield name="bumps" file="bumps.bin" size="{f(rx, ry, hmax-hmin, 0.1)}"/>'
        terrain_geoms = (f'\n    <geom name="floor" class="terrain" type="plane" pos="0 0 {hmin-0.03:.4f}" size="0 0 0.05" material="grid"/>'
                         f'\n    <geom name="bumps" class="terrain" type="hfield" hfield="bumps" pos="{f(xc, 0, hmin)}" material="grid"/>')
    elif terrain in STAIRS:
        h, T = STAIRS[terrain]
        terrain_geoms = '\n    <geom name="floor" class="terrain" type="plane" size="0 0 0.05" material="grid"/>'
        for i in range(STAIR_N):
            top = (i+1)*h; ln = T if i < STAIR_N-1 else STAIR_LANDING; xa = STAIR_X0+i*T
            terrain_geoms += (f'\n    <geom name="stair_{i}" class="terrain" type="box" pos="{f(xa+ln/2, 0, top/2)}" '
                              f'size="{f(ln/2, STAIR_HALF_W, top/2)}" material="stair"/>')
    else:
        raise ValueError(f'未知地形 {terrain}，可选 {TERRAINS}')
    return f'''<!-- 由 build_mjcf.py 根据 Robot_Parameters_V2.json 自动生成，不要手改。地形：{terrain} -->
<mujoco model="V2_DualMode_{terrain}">
  <compiler angle="radian" inertiafromgeom="false" autolimits="true"/>
  <option timestep="{sim['timestep']:.9g}" integrator="{sim['integrator']}" solver="{sim['solver']}" iterations="{sim['iterations']}" gravity="0 0 -9.81"/>
  <size memory="20M"/>
  <visual>
    <global offwidth="1280" offheight="720" azimuth="-60" elevation="-15"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.80 0.88 0.96" rgb2="0.98 0.99 1" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.84 0.86 0.88" rgb2="0.74 0.76 0.79" width="256" height="256"/>
    <material name="grid" texture="grid" texrepeat="1 1" texuniform="true" reflectance="0"/>
    <material name="stair" rgba="0.80 0.74 0.64 1"/>{asset_extra}
  </asset>
{default}
  <worldbody>
    <light name="sun" directional="true" pos="0 0 6" dir="-0.3 0.5 -1" diffuse="0.75 0.75 0.75" castshadow="true"/>{terrain_geoms}{robot}
  </worldbody>
{actuator}
{sensor}
{equality}
{keyframe}
</mujoco>
'''


def build_all(P=None, verbose=True):
    P = P or load_params()
    paths = []
    for t in TERRAINS:
        path = HERE/f'v2_{t}.xml'; path.write_text(scene_xml(P, t), encoding='utf-8'); paths.append(path)
        if verbose: print('wrote', path.name)
    return paths


def ensure_built(terrain, force=False):
    """返回场景 XML 路径；文件不存在，或者 JSON / 本脚本比它新，就重新生成全部场景。"""
    path = HERE/f'v2_{terrain}.xml'
    newest_src = max(JSON_PATH.stat().st_mtime, Path(__file__).stat().st_mtime)
    if force or not path.exists() or path.stat().st_mtime < newest_src or (terrain == 'bumps' and not (HERE/'bumps.bin').exists()):
        build_all(verbose=False)
    return path


if __name__ == '__main__':
    build_all()
