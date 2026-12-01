"""A1 kinematics, statics and design-constraint analysis (NumPy/Matplotlib only).

Outputs (A1_Design_and_Model/results):
  A1_kinematics.json         closure/Jacobian checks, key poses, condition numbers, joint ranges, statics
  A1_workspace_condition.png O-space and joint-space condition-number maps with every task pose
  A1_constraint_map.png      lower-link length vs wheel radius design map with V1 and V2
Run from anywhere: python A1_Design_and_Model/code/a1_analysis.py
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1] / 'results'
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / '00_Shared' / 'model'))
from build_mjcf import FiveBar, load_params, pose_table  # noqa: E402

P = load_params()
FB = FiveBar(P)
PAR = P['parameters']
G = 9.81


# ------------------------------------------------------------------ kinematics
def e(a):
    return np.array([math.cos(a), math.sin(a)])


def e_perp(a):
    return np.array([-math.sin(a), math.cos(a)])


def jacobian(qb, qc):
    """Analytic J_v = H^-1 K from the two link-length constraints (A1 README)."""
    A, D, O = FB.points(qb, qc)
    u, v = O - A, O - D
    H = np.vstack([u, v])
    K = np.diag([FB.L * u @ e_perp(qb), FB.L * v @ e_perp(qc)])
    return np.linalg.solve(H, K), H, K


def jacobian_fd(qb, qc, h=1e-6):
    return np.column_stack([(FB.points(qb + h, qc)[2] - FB.points(qb - h, qc)[2]) / (2 * h),
                            (FB.points(qb, qc + h)[2] - FB.points(qb, qc - h)[2]) / (2 * h)])


def cond_at(O):
    qb, qc = FB.ik(O)
    return float(np.linalg.cond(jacobian(qb, qc)[0]))


def ao_rate_jacobian(qb, qc, h=1e-6):
    """d(phi_AO)/dq: how the wheel-motor reaction on AO loads the two hip joints."""
    f = lambda a, b: FB.passive(a, b)[2]
    return np.array([(f(qb + h, qc) - f(qb - h, qc)) / (2 * h), (f(qb, qc + h) - f(qb, qc - h)) / (2 * h)])


def checks():
    """IK -> FK closure over random axle positions, and analytic vs finite-difference Jacobian."""
    rng = np.random.default_rng(239)
    closure, jac_err, n = 0.0, 0.0, 0
    while n < 2000:
        O = np.array([rng.uniform(-0.2, 0.2), rng.uniform(-0.42, -0.06)])
        try:
            qb, qc = FB.ik(O)
        except ValueError:
            continue
        closure = max(closure, float(np.linalg.norm(FB.points(qb, qc)[2] - O)))
        jac_err = max(jac_err, float(np.abs(jacobian(qb, qc)[0] - jacobian_fd(qb, qc)).max()))
        n += 1
    return dict(samples=n, ik_fk_closure_max_m=closure, jacobian_vs_fd_max_m_per_rad=jac_err)


# ------------------------------------------------------------------ statics
def static_joint_torques(pose):
    """Per-joint holding torque by virtual work with every link's weight (both legs share the load).

    V = m g (com - axle) projected on world vertical; tau_j = dV/dq_j.
    Also returns the lumped estimate tau = J_v^T [0, m_pend g / 2] (all weight treated as acting at O).
    """
    pt = pose_table(P, FB)[pose]
    q4 = np.array([pt['qB'], pt['qC'], pt['qB'], pt['qC']])
    up = 1.0 if pt['theta_b'] == 0 else -1.0       # body-frame z is world-up when upright, world-down inverted

    def V(q):
        com, axle = FB.pend_com(q)
        return FB.m_pend * G * up * (com[1] - axle[1])
    h = 1e-6
    tau = [(V(q4 + np.eye(4)[j] * h) - V(q4 - np.eye(4)[j] * h)) / (2 * h) for j in range(2)]
    J = jacobian(pt['qB'], pt['qC'])[0]
    lumped = J.T @ np.array([0.0, up * FB.m_pend * G / 2])
    return dict(virtual_work_Nm=[float(t) for t in tau], lumped_at_O_Nm=[float(t) for t in lumped])


# ------------------------------------------------------------------ dynamics (reduced model checks)
def wip_checks():
    w = P['wip']
    out = {}
    a = w['m_w'] + w['I_w'] / w['r'] ** 2 + w['m_p']
    for name, key, sign in (('stand', 'stand', 1), ('hang', 'hang', -1)):
        p = w['poses'][key]
        mp, d = w['m_p'], p['d']
        J = p['Ip'] + mp * d * d
        M = np.array([[a, sign * mp * d], [sign * mp * d, J]])
        Kg = np.array([[0, 0], [0, -sign * mp * G * d]])      # generalised stiffness about the equilibrium
        lam = np.linalg.eigvals(np.linalg.solve(M, -Kg))
        if sign > 0:
            out['upright_divergence_rate_per_s'] = float(np.sqrt(np.max(lam.real)))
        else:
            out['hang_freq_wheels_free_Hz'] = float(np.sqrt(np.max(-lam.real)) / (2 * math.pi))
            out['hang_freq_axle_fixed_Hz'] = float(math.sqrt(mp * G * d / J) / (2 * math.pi))
    return out


# ------------------------------------------------------------------ task poses
def stair_keyframes():
    path = ROOT / 'A4_Stair_Climbing' / 'results' / 'A4_keyframes.csv'
    rows = []
    with open(path, encoding='utf-8-sig') as stream:
        for r in csv.DictReader(stream):
            for side in ('L', 'R'):
                qb, qc = math.radians(float(r[f'{side}_B_deg'])), math.radians(float(r[f'{side}_C_deg']))
                O = FB.points(qb, qc)[2]
                rows.append(dict(terrain=r['terrain_mm'], phase=r['phase'], side=side, qB=qb, qC=qc,
                                 O=O.tolist(), cond=float(np.linalg.cond(jacobian(qb, qc)[0]))))
    return rows


def task_poses():
    pt = pose_table(P, FB)
    stand = pt['stand']['O']
    poses = {n: dict(O=p['O'].tolist(), q_deg=np.degrees([p['qB'], p['qC']]).tolist(),
                     cond=cond_at(p['O'])) for n, p in pt.items()}
    stroke = {f'{dz * 1000:+.0f} mm': cond_at(stand + [0, dz]) for dz in np.linspace(-0.06, 0.06, 13)}
    poses['stand_stroke'] = dict(cond_by_offset=stroke, min=min(stroke.values()), max=max(stroke.values()))
    return poses


# ------------------------------------------------------------------ constraint map
def stroke_ok(l, cond_limit=2.0):
    """Stand pose (q = -135/-45 deg) must allow a +-60 mm stroke with condition number <= cond_limit."""
    fb = FiveBar(P)
    fb.l = l
    A, D, O = fb.points(math.radians(PAR['qB_stand_deg']), math.radians(PAR['qC_stand_deg']))
    worst = 0.0
    for dz in np.linspace(-0.06, 0.06, 13):
        try:
            qb, qc = fb.ik(O + [0, dz])
        except ValueError:
            return False, math.inf
        Ab, Db, Ob = fb.points(qb, qc)
        u, v = Ob - Ab, Ob - Db
        K = np.diag([fb.L * u @ e_perp(qb), fb.L * v @ e_perp(qc)])
        worst = max(worst, np.linalg.cond(np.linalg.solve(np.vstack([u, v]), K)))
    return worst <= cond_limit, worst


def constraint_map(ax):
    ls = np.linspace(0.15, 0.36, 211)
    rs = np.linspace(0.18, 0.38, 201)
    Lg, Rg = np.meshgrid(ls, rs)
    sweep = P['flip_envelope']['max_radius_about_axle']
    O_compact = np.array([0.0, -PAR['d_flip']])
    reach_compact = FB.L + np.linalg.norm(O_compact - FB.B)
    stroke = np.array([stroke_ok(l)[0] for l in ls])
    l_stroke_min = ls[np.argmax(stroke)] if stroke.any() else None
    rules = [
        ('elbow boss inside the wheel when flipping: l + 20 mm < r - 20 mm', Rg >= Lg + 0.04, '#D85A30'),
        (f'body / motor sweep < r (sweep {sweep * 1000:.0f} mm)', Rg >= sweep, '#7F77DD'),
        ('17 cm riser reachable: r >= 0.29 m', Rg >= 0.29, '#1D9E75'),
        (f'compact pose reachable: l <= {reach_compact * 1000:.0f} mm', Lg <= reach_compact, '#BA7517'),
        ('+-60 mm stroke with cond <= 2 at the stand pose', np.broadcast_to(stroke, Lg.shape), '#378ADD'),
    ]
    feasible = np.ones_like(Lg, bool)
    for _, ok, _ in rules:
        feasible &= ok
    ax.contourf(Lg * 1000, Rg * 1000, feasible, levels=[0.5, 1.5], colors=['#EAF3DE'])
    for label, ok, color in rules:
        ax.contour(Lg * 1000, Rg * 1000, ok.astype(float), levels=[0.5], colors=[color], linewidths=1.6)
        ax.plot([], [], color=color, label=label)
    ax.scatter([240], [300], color='black', zorder=5)
    ax.annotate('V2 (240, 300)', (240, 300), xytext=(246, 304), fontsize=9)
    ax.scatter([300], [230], color='#A32D2D', marker='x', zorder=5)
    ax.annotate('V1 (300, 230)*', (300, 230), xytext=(306, 226), fontsize=9, color='#A32D2D')
    ax.set(xlabel='lower link length l = AO = DO (mm)', ylabel='wheel radius r (mm)',
           title='Design constraints (green = all satisfied; L = 190 mm, b = 110 mm held fixed)')
    ax.legend(loc='lower left', fontsize=7.5, framealpha=0.9)
    ax.text(0.99, 0.99, '* V1 also had L = 250 mm, b = 100 mm; shown for reference', transform=ax.transAxes,
            ha='right', va='top', fontsize=7.5, color='#5F5E5A')
    margins = dict(elbow_margin_mm=(0.30 - 0.04 - 0.24) * 1000, sweep_margin_mm=(0.30 - sweep) * 1000,
                   stair_margin_mm=(0.30 - 0.29) * 1000, compact_reach_margin_mm=(reach_compact - 0.24) * 1000,
                   stroke_worst_cond_at_V2=stroke_ok(0.24)[1],
                   stroke_min_l_mm=None if l_stroke_min is None else float(l_stroke_min * 1000))
    return margins


# ------------------------------------------------------------------ figures
def workspace_figure(poses, keyframes, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    xs, zs = np.linspace(-0.28, 0.44, 289), np.linspace(-0.44, -0.01, 216)
    C = np.full((zs.size, xs.size), np.nan)
    for i, z in enumerate(zs):
        for j, x in enumerate(xs):
            try:
                C[i, j] = cond_at([x, z])
            except (ValueError, np.linalg.LinAlgError):
                pass
    lo = np.radians(P['joint_ranges_deg']['model']['qB']); hi = np.radians(P['joint_ranges_deg']['model']['qC'])
    qbs, qcs = np.linspace(lo[0] - 0.2, lo[1] + 0.2, 220), np.linspace(hi[0] - 0.2, hi[1] + 0.2, 220)
    Q = np.full((qcs.size, qbs.size), np.nan)
    for i, qc in enumerate(qcs):
        for j, qb in enumerate(qbs):
            A, D, _ = FB.points(qb, qc)
            if np.linalg.norm(D - A) < 2 * FB.l:
                Q[i, j] = np.linalg.cond(jacobian(qb, qc)[0])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), layout='constrained')
    norm = LogNorm(1, 30)
    ax = axes[0]
    im = ax.pcolormesh(xs * 1000, zs * 1000, np.clip(C, 1, 30), norm=norm, cmap='viridis_r', shading='auto')
    ax.contour(xs * 1000, zs * 1000, np.nan_to_num(C, nan=1e3), levels=[6], colors='white', linewidths=1)
    st = np.array(poses['stand']['O'])
    ax.plot([st[0] * 1000] * 2, [(st[1] - 0.06) * 1000, (st[1] + 0.06) * 1000], color='#D85A30', lw=4,
            label='stand +-60 mm stroke')
    for name, marker in (('stand', 'o'), ('compact', 's'), ('hang', '^')):
        O = np.array(poses[name]['O']) * 1000
        ax.scatter(*O, marker=marker, s=60, color='white', edgecolor='black', zorder=5,
                   label=f'{name} (cond {poses[name]["cond"]:.2f})')
    kf = np.array([k['O'] for k in keyframes]) * 1000
    ax.scatter(kf[:, 0], kf[:, 1], s=18, color='#F0997B', edgecolor='#712B13', zorder=4,
               label=f'stair keyframes (max cond {max(k["cond"] for k in keyframes):.2f})')
    ax.scatter([FB.B[0] * 1000, FB.C[0] * 1000], [0, 0], marker='P', color='black', s=50, label='hips B, C')
    ax.set(xlabel='O x in body frame (mm)', ylabel='O z in body frame (mm)', aspect='equal',
           title='Workspace of wheel axle O (white line: condition number 6)')
    ax.legend(fontsize=7.5, loc='lower right')
    fig.colorbar(im, ax=ax, label='condition number of J_v')
    ax = axes[1]
    im = ax.pcolormesh(np.degrees(qbs), np.degrees(qcs), np.clip(Q, 1, 30), norm=norm, cmap='viridis_r', shading='auto')
    for key, style, label in (('used', '-', 'range used by all motions'), ('model', '--', 'model / mechanical limit')):
        b, c = P['joint_ranges_deg'][key]['qB'], P['joint_ranges_deg'][key]['qC']
        ax.plot([b[0], b[1], b[1], b[0], b[0]], [c[0], c[0], c[1], c[1], c[0]], style, color='white', lw=1.4, label=label)
    for name, marker in (('stand', 'o'), ('compact', 's'), ('hang', '^')):
        q = poses[name]['q_deg']
        ax.scatter(*q, marker=marker, s=60, color='white', edgecolor='black', zorder=5, label=name)
    ax.scatter(np.degrees([k['qB'] for k in keyframes]), np.degrees([k['qC'] for k in keyframes]), s=18,
               color='#F0997B', edgecolor='#712B13', zorder=4, label='stair keyframes')
    ax.set(xlabel='q_B (deg)', ylabel='q_C (deg)', title='Joint space (blank: links cannot close)')
    ax.legend(fontsize=7.5, loc='upper right')
    fig.colorbar(im, ax=ax, label='condition number of J_v')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def constraint_figure(path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.5, 6.2), layout='constrained')
    margins = constraint_map(ax)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return margins


def main():
    poses = task_poses()
    keyframes = stair_keyframes()
    used = P['joint_ranges_deg']['used']
    kq = np.degrees([[k['qB'], k['qC']] for k in keyframes])
    within = bool(np.all((kq[:, 0] >= used['qB'][0] - 1e-6) & (kq[:, 0] <= used['qB'][1] + 1e-6)
                         & (kq[:, 1] >= used['qC'][0] - 1e-6) & (kq[:, 1] <= used['qC'][1] + 1e-6)))
    pt = pose_table(P, FB)['compact']
    ao = ao_rate_jacobian(pt['qB'], pt['qC']) * 6.0
    result = dict(
        checks=checks(), poses=poses,
        stand_jacobian_m_per_rad=jacobian(*np.radians([PAR['qB_stand_deg'], PAR['qC_stand_deg']]))[0].tolist(),
        stair_keyframes=dict(count=len(keyframes), max_cond=max(k['cond'] for k in keyframes),
                             within_used_joint_range=within,
                             above_cond_6=sorted({(k['terrain'], k['phase'], round(k['cond'], 2))
                                                  for k in keyframes if k['cond'] > 6})),
        static_torque=dict(stand=static_joint_torques('stand'), hang=static_joint_torques('hang')),
        hub_reaction_compact_6Nm_extra_joint_torque_Nm=ao.tolist(),
        reduced_dynamics=wip_checks(),
    )
    workspace_figure(poses, keyframes, OUT / 'A1_workspace_condition.png')
    result['constraint_margins'] = constraint_figure(OUT / 'A1_constraint_map.png')
    (OUT / 'A1_kinematics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'poses'}, indent=1))


if __name__ == '__main__':
    main()
