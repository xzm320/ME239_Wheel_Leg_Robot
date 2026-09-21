# ME239 轮腿机器人

## 目标与车型

本项目研究双轮腿车在崎岖地面高速行驶时的轮地冲击和车身失稳。比较对象共用底盘尺寸、轮距、车轮、地形、传感器、控制结构与执行器上限；各自的反馈参数独立整定。

| 车型 | 腿部结构 | 初始底盘坐标高度 | 仿真整车质量 |
| --- | --- | ---: | ---: |
| `control` | 刚性髋座、串联二连杆腿 | 0.408 m | 20.68 kg |
| `4-bar` | 柔性髋、带弹性下连杆的四连杆、两级伸缩横杆 | 0.354 m | 27.58 kg |

## 尺寸与组件

两车的髋关节中心距为 0.6822 m，车轮外侧总宽为 0.7462 m。底盘长 × 宽为 0.190 × 0.656 m，车轮直径 × 宽为 0.240 × 0.064 m，单根腿杆长约 0.190 m。底盘、电池和计算单元按 6.50 kg 建模；每个轮毂电机与车轮为 4.00 kg，每个关节电机为 1.20 kg，每根连杆为 0.22 kg。这些质量和额定输出是仿真设计假设，实物选型后需更新。

`4-bar` 的横杆名义跨距为 0.240 m，两级合计伸缩行程为 0.180 m，执行器峰值推力限制为 1000 N。柔性髋允许 x 方向总行程 0.060 m、z 方向总行程 0.080 m；被动弹簧刚度分别为 3000 和 4500 N/m。四个下连杆弯曲铰的弹簧刚度为 600 N·m/rad，活动范围为 ±0.12 rad。完整参数见 [模型规格](models/specifications.json)。

## 可控制关节

| 车型 | 关节 | 控制方式 | 限制 |
| --- | --- | --- | --- |
| 两车 | 左右车轮 | 力矩 | 每轮 ±45 N·m |
| `control` | 左右 hip、knee | 位置 | 每关节 ±40 N·m |
| `4-bar` | 左右 hip | 位置 | 每关节 ±40 N·m |
| `4-bar` | 左右伸缩横杆 | 位置 | 每侧 ±1000 N |

柔性髋滑轨、下连杆弯曲铰和四连杆闭环铰链是被动关节。行驶时，两车都用速度 PI 与机体 Pitch PD 控制共同轮矩，用左右腿差动控制 Roll，用左右轮差动力矩控制航向。`4-bar` 崎岖地形模式的 Pitch PD 为 320/65，速度 PI 为 0.065/0.003；参数位于 [controller.py](scripts/controller.py)。

## 地形与测速

两车共用 160 × 30 m 的 Perlin 高度场，网格分辨率 0.02 m，随机种子为 `20260917`。x = 4 m 为起点，x = 10–140 m 为连续崎岖测速段。全程完成条件：180 秒内到达终点，底盘没有接触地形，机体没有持续倒置 0.5 秒，也没有驶出 ±14 m 测试走廊。倒置指 Roll 或 Pitch 的绝对值达到 90°。

| 车型 | 速度指令 | 最佳已测崎岖段实际均速 | 该次最大 Roll |
| --- | ---: | ---: | ---: |
| `control` | 6.2 m/s | 4.96 m/s | 24.8° |
| `4-bar` | 6.5 m/s | 5.62 m/s | 23.2° |

在相同的 6.5 m/s 指令下，`4-bar` 完成全程，`control` 在 x≈44 m 底盘触地。结果来自单一固定地形和已测试参数，不代表通用最高速度。[control 数据](results/comparison_contact_control_20260921.json)与 [4-bar 数据](results/final_fourbar_compliant_pid_20260921.json)保留了原始测速记录。

## 运行

需要 Python 3.12 和 `uv`。在仓库根目录执行：

```powershell
uv sync --frozen
uv run --frozen python scripts/simulate.py --robot control --mode stand
uv run --frozen python scripts/simulate.py --robot 4-bar --mode stand
uv run --frozen python scripts/simulate.py --robot control --mode rough --speed 6.2
uv run --frozen python scripts/simulate.py --robot 4-bar --mode rough --speed 6.5
```

Viewer 中按 `=` / `-` 调整目标速度，按 `,` / `.` 调整转向，按 `/` 回中，按 `Enter` 停车，按 `Backspace` 或 `Home` 重置。

复现测速：

```powershell
uv run --frozen python scripts/speed_limit.py --robot control --speeds 6.2 6.5 --criterion contact
uv run --frozen python scripts/speed_limit.py --robot 4-bar --speeds 6.5 --criterion contact
```

## 三分钟英文汇报

[最终 PPT](presentation/output/ME239_3min_EN_Compliant_v3_20260921.pptx) · [英文讲稿](presentation/Presentation_Guide_Compliant_EN.md)

[control 崎岖路面全程](presentation/media/control_contact_best_6p2_20260921.mp4) · [4-bar 崎岖路面全程](presentation/media/4-bar_compliant_pid_6p5_20260921.mp4) · [control 同指令触地](presentation/media/control_ground_contact_6p5_20260921.mp4)

[control 站立](presentation/media/control_stand_tuned.mp4) · [4-bar 站立](presentation/media/4-bar_long_compliant_stand_20260921.mp4)
