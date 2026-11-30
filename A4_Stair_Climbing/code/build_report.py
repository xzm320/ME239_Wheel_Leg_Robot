"""Write a Chinese explanation and an explicit acceptance table."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'A4_Stair_Climbing/results'
summaries={label:json.loads((OUT/f'A4_validated_{label}.json').read_text()) for label in ('150_300','170_280')}
bound=json.loads((OUT/'A4_K3_geometry_bound.json').read_text())['170_280']
all_static=all(s['qp_feasible']==s['qp_samples'] for s in summaries.values())
lines=['# A4 三点支撑爬楼梯说明与验收记录','',
'本文件根据实际仿真日志生成。两种楼梯采用同一机器人模型、重力、碰撞和电机限幅。视频回放保存的物理仿真状态。','',
'## 这部分到底在做什么','',
'机器人先以倒置吊挂姿态靠近楼梯，将机身上盖搭在踏面上，借助机身支撑依次抬起左右轮，再恢复吊挂姿态。重复三次即可爬上三级。用机身承重可以让另一侧轮子暂时离开地面。','',
'验证工况为 150/300 mm 和 170/280 mm，数字分别表示踢面高度与踏面深度。180/260 mm 的踏面余量约为 −15 mm，列为当前方案的能力范围之外。','',
'## 交付内容','',
'- planner.py 给出关键帧、五次插值和五杆机构逆运动学。',
'- stair_sequence.py 实现力矩控制、接触阶段确认、暂停和恢复。',
'- contact_qp.py 求解接触力和执行器力矩的静力平衡，包含单向法向力、保守摩擦锥和电机限幅。',
'- validate_stairs.py 运行两种楼梯的连续三阶和逐级五秒停驻，保存实际力矩、状态和 QP 记录。',
'- render_recording.py 从保存的状态生成双视角视频。',
'- plot_validation.py 绘制轮子高度、关节与轮子力矩、支撑裕度和接触力，并比较 A/B 承重阶段。','',
'## 控制如何工作','',
'关节控制使用目标角误差反馈、速度阻尼和几何重力补偿。轮子使用机身俯仰反馈。前伸阶段在 QP 有可行解时，以 10% 权重混合 QP 的轮子前馈结果；无可行解时保留几何前馈。150/300 的机身支撑阶段每轮维持 6 N·m；170/280 抬轮期间向支撑轮分配 8 N·m、移动轮分配 4 N·m。吊挂和抬身阶段把机身相对轮轴向前放置 30 mm，使水平姿态与贴边所需的正向力矩兼容；保留 1 N·m 的贴边预压力下限。支撑建立、左右承重切换和支撑退出均采用 0.5 秒五次平滑过渡。','',
'初始位置直接放在 K0。前伸轨迹在第 8～10 秒同步降低机身，第 9.5 秒开始平滑建立机身承重，缩短前伸末段悬空的时间。第 15 秒必须检测到机身接触法向力超过 5 N，才允许进入第一只轮子的抬升轨迹。左轮上阶、双轮上阶和恢复吊挂均设接触门限。条件不满足时冻结参考进度，持续超过五秒报告失败。双轮上阶后在第 29 秒开始恢复姿态反馈，避免固定支撑力矩继续推歪机身。','',
'两种工况均采用 0.1 ms 物理积分步长，以降低轮胎与台阶边沿的数值接触抖动，控制周期均为 2 ms。几何、质量、摩擦系数和电机限幅采用共享模型参数。实时前馈使用保守的四面摩擦锥，最终离线验收采用更精细的十六面内接摩擦锥，每 40 ms 校核一次。','',
'离线校核遇到 QP 未收敛或报告无解时，另用线性规划检查同一组平衡、摩擦和力矩约束。获得可行点而未认证 QP 最优性的样本在 JSON 中明确标注 LP fallback；统计表计算静力约束的可行性。','',
'抬轮时使用机身横滚反馈，对左右腿的目标高度做方向相反的小幅修正；单侧修正限制在 8 mm 内，进入和退出均平滑处理。修正后的关节目标仍通过力矩控制跟踪，未改变机身或轮子的物理位置约束。','',
'## 实测结果','',
'| 工况 mm | 连爬三级 | 关节实际峰值 N·m | 轮子实际峰值 N·m | 接触力低于 1 N 的控制周期数 | 最小投影裕度 mm | 静力约束可行采样 |',
'|---|---|---|---|---|---|---|']
for label,s in summaries.items():
    peaks=s['actuator_peaks']
    lines.append(f"| {label.replace('_',' / ')} | {'通过' if s['three_steps'] else '不通过'} | {max(peaks[:4]):.3f} | {max(peaks[4:]):.3f} | {s['airborne_control_steps']} | {1000*s['minimum_projected_margin_m']:.2f} | {s['qp_feasible']} / {s['qp_samples']} |")
lines += ['', '每个控制周期为 2 ms。实际执行器峰值从全部控制周期统计。接触力低于 1 N 用于检测失去有效支撑，不把零法向力的碰撞候选点算作承重。','',
'## 本轮姿态修正','',
'原版吊挂参考把机身中心设在轮轴正下方，同时要求轮子持续正向预压，两者使机身在抬身和级间等待时产生明显俯仰。新版把吊挂机身前移 30 mm，使重力力臂与正向贴边压力兼容；只在仿真开始时设置闭链 K0 初始状态，运行期间全部由力矩驱动。机身支撑先确认再抬轮，双轮上阶后尽早恢复平衡反馈。以下是完整三级轨迹、每 2 ms 统计的姿态峰值。','',
'| 工况 mm | 最大俯仰偏差 ° | 最大横滚偏差 ° | 最大单部件接触力 N |',
'|---|---|---|---|']
for label,s in summaries.items():
    lines.append(f"| {label.replace('_',' / ')} | {s['peak_pitch_deg']:.3f} | {s['peak_roll_deg']:.3f} | {s['peak_contact_force_N']:.2f} |")
comparison_path=OUT/'A4_posture_comparison.json'
if comparison_path.exists():
    comparison=json.loads(comparison_path.read_text())
    lines+=['','旧版和新版按相同 40 ms 采样率对比，详见 A4_posture_comparison.png。同一阶段的实际状态截图见 A4_posture_before_after.png。']
    for label,row in comparison.items():
        lines.append(f"{label.replace('_',' / ')} 的最大俯仰偏差从 {row['before']['pitch_peak_deg']:.2f}° 降至 {row['after']['pitch_peak_deg']:.2f}°。")
lines += ['',
'## 暂停与恢复','']
for label,s in summaries.items():
    ranges=[max(p['position_range_m']) for p in s['pauses'] if p['position_range_m']]
    lines.append(f"{label.replace('_',' / ')} 工况记录了 {len(s['pauses'])} 次逐级暂停，每次五秒。暂停期间单坐标最大变化为 {1000*max(ranges):.3f} mm。" if ranges else f'{label} 未取得完整暂停记录。')
lines += ['', '## 验收结论与指标适用范围','',
'“全程支撑多边形裕度至少 2 cm”按 README 的字面定义不通过。机身悬空、两轮着地时，水平接触投影接近线段；机身前伸、轮子抵住台阶边沿时，还存在不同高度和方向的接触力。单纯的水平凸包距离不足以表达这类接触的完整力矩平衡。因此，本报告同时给出原定义的曲线和带摩擦约束的静力 QP 可行性。负裕度和不可行 QP 均保留在结果中。','',
f"对 170/280 的水平倒置 K3 起始姿态做了独立几何检查。在机身和上层轮子都向前放到零间隙的位置时，质心相对当前台阶边沿的纵向坐标为 {bound['com_x_from_nose_m']*1000:.2f} mm。下层轮子离地后，其余接触投影均在边沿前方。与至少 20 mm 的要求相比，相差 {bound['shortfall_m']*1000:.2f} mm。该参考姿态无法满足这条投影裕度要求。计算程序和数值在 check_k3_margin.py 与 A4_K3_geometry_bound.json 中。此结论限定于当前水平倒置的关键帧。",'',
('全部已审计采样满足静力约束。该结论适用于每 40 ms 的采样状态，不替代采样间连续时间的证明，也不等于满足 2 cm 投影裕度。' if all_static else '静力 QP 在部分运动姿态无解，说明本次动态爬升轨迹尚不能被证明为全程准静态。QP 前馈采用有解时混合、无解时回退的策略，不能据此宣称全部采样都通过静力验证。'),'',
'三级爬升、停驻、电机限幅、保持接触和静态支撑分别检查。任何未通过的项目均不能用视频视觉效果替代。当前结果的适用范围是上述标称模型和两种楼梯尺寸。','',
'## A、B、C 三种方案','',
'A 使用轮毂较高力矩将悬空机身前送。B 利用踏面承托机身后再抬轮，图中比较两种承重阶段的实测轮毂总力矩。C 是通过摆动能量前送机身的动态备选，需要与 A3 模式切换配合；本次采用 A+B，C 在对比图中标明未选用，不为它编造实测力矩。','',
'## 文件如何阅读','',
'先看 A4_validated_150_300.mp4 和 A4_validated_170_280.mp4，再看 A4_validation_150_300.png 与 A4_validation_170_280.png。JSON 保存验收数值及接触门限事件。NPZ 保存完整控制周期测量和用于回放的状态。A4_qp_*.json 保存每次优化的状态、接触力、力矩和残差。','',
'A4_recording_audit.json 保存逐帧机身倒置检查、闭链约束残差与软接触穿透量。A4_keyframes.csv 列出关键帧的目标关节角和轮轴位置，可直接用 Excel 打开。','',
'A4_data_schema.json 说明 NPZ 测量数组的 26 列名称和单位，包括新增的俯仰、横滚、角速度与偏航记录。A4_posture_comparison.png 对比修改前后的完整姿态曲线。','',
'## 复现','',
'在项目根目录的 PowerShell 中运行以下命令。重复运行将覆盖对应结果。','',
'```powershell',
'.\\.venv\\Scripts\\python.exe A4_Stair_Climbing/code/validate_stairs.py --terrain 150_300',
'.\\.venv\\Scripts\\python.exe A4_Stair_Climbing/code/validate_stairs.py --terrain 170_280',
'.\\.venv\\Scripts\\python.exe A4_Stair_Climbing/code/certify_contacts.py --terrain 150_300',
'.\\.venv\\Scripts\\python.exe A4_Stair_Climbing/code/certify_contacts.py --terrain 170_280',
'.\\.venv\\Scripts\\python.exe A4_Stair_Climbing/code/render_recording.py --terrain 150_300',
'.\\.venv\\Scripts\\python.exe A4_Stair_Climbing/code/render_recording.py --terrain 170_280',
'.\\.venv\\Scripts\\python.exe A4_Stair_Climbing/code/plot_validation.py',
'.\\.venv\\Scripts\\python.exe A4_Stair_Climbing/code/audit_recording.py',
'.\\.venv\\Scripts\\python.exe A4_Stair_Climbing/code/check_k3_margin.py',
'.\\.venv\\Scripts\\python.exe A4_Stair_Climbing/code/build_report.py',
'```','']
(OUT/'A4_explanation.md').write_text('\n'.join(line.replace(chr(92)*2,chr(92)) for line in lines),encoding='utf-8')
quick=['第四部分：机器人怎样倒着爬楼梯','',
'它先把机身的盖板搭在台阶上，让台阶分担重量，再先后抬起左右轮，最后恢复吊挂姿态。这样重复三次，就完成三级楼梯。',
'程序分三块：规划器决定各阶段姿态，控制器给电机输出力矩，接触检测确认机身和轮子已经站稳才进入下一阶段。QP 是一个接触力分配计算器，检查这些接触力能否满足平衡、摩擦和电机力矩限制。','',
'本轮主要修正：吊挂时把机身向前移 30 mm，让贴边压力与水平姿态匹配；先确认机身承重再抬轮；平滑切换承重力矩；双轮上阶后及时恢复姿态控制。仿真运行中没有强行设置机器人位置。','',
'完整三级与停驻测试结果：']
for label,s in summaries.items():
    quick.append(f"{label.replace('_','/')} mm 楼梯：三级爬升{'通过' if s['three_steps'] else '不通过'}，最大俯仰偏差 {s['peak_pitch_deg']:.2f} 度，最大横滚 {s['peak_roll_deg']:.2f} 度，关节最大 {max(s['actuator_peaks'][:4]):.2f} N·m，轮子最大 {max(s['actuator_peaks'][4:]):.2f} N·m；失去有效接触的控制周期数 {s['airborne_control_steps']}。")
quick+=['','验收边界：姿态、爬阶和力矩要与静力稳定性分开看。原 README 要求的全程 2 cm 支撑裕度仍不通过；静力可行性逐样本结果见正式报告。170/280 的水平倒置 K3 关键姿态存在几何限制，不能把视频顺畅等同于全部指标通过。','',
'先看 results 文件夹的两个 A4_validated 视频，再看 A4_posture_before_after.png 和 A4_posture_comparison.png。详细数值在 A4_explanation.md，全部源码在 code 文件夹。运行 A4_Stair_Climbing/run_all.bat 可以重新生成结果。']
(OUT/'A4_quick_guide.txt').write_text('\n'.join(quick),encoding='utf-8-sig')
columns=['time_s','sequence_clock_s','hip_L_B_Nm','hip_L_C_Nm','hip_R_B_Nm','hip_R_C_Nm','wheel_L_Nm','wheel_R_Nm','body_x_m','body_y_m','body_z_m','projected_support_margin_m','wheel_L_x_m','wheel_L_y_m','wheel_L_z_m','wheel_R_x_m','wheel_R_y_m','wheel_R_z_m','tire_L_normal_force_N','tire_R_normal_force_N','lid_pad_normal_force_N','body_box_normal_force_N','body_pitch_deg','body_roll_deg','body_angular_speed_rad_s','body_yaw_deg']
schema=dict(measurement_columns={str(i):name for i,name in enumerate(columns)},measurement_period_s=.002,frame_period_s=.04,frame_layout='qpos followed by qvel; nq is saved in the NPZ',coordinates='world X forward, Y left, Z up; body attitude is relative to inverted level',torque_values='actual applied actuator controls after limits',summary_acceptance='Boolean checks are independent; all original requirements pass only if every check is true')
(OUT/'A4_data_schema.json').write_text(json.dumps(schema,indent=2),encoding='utf-8')
