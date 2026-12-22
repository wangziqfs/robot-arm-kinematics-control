# 六自由度机械臂运动学、轨迹规划与控制

我用 Robotics Toolbox 与 MuJoCo 交叉验证运动学，比较轨迹插值方法，再在关节空间考察控制增益对跟踪误差与峰值力矩的影响。

## 增益调高，误差和力矩怎样变化？

在同一条关节参考轨迹下，PUMA560 计算力矩 PD 仿真得到下表。对比低、高两组，关节角均方根误差降低 **45.9%**，最大力矩增加 **1.146 N·m**。三组最大关节误差均为 0.403515 rad，说明均方根误差的改善不能代表瞬时最大偏差也减小。

| 增益组 | Kp | Kd | RMSE（rad） | 最大力矩（N·m） |
| --- | ---: | ---: | ---: | ---: |
| 低 | 50 | 10 | 0.099716 | 52.667 |
| 中 | 200 | 30 | 0.071074 | 53.035 |
| 高 | 500 | 50 | 0.053904 | 53.813 |

数值摘自实验三课程报告。报告中的 PD 脚本版本和仓库中的 `PD_Control_demo_original.py` 不同。上表供核对报告，尚未通过当前脚本逐值复现。

## 从模型到控制

| 实验 | 代码入口 | 核对内容 |
| --- | --- | --- |
| 运动学 | `experiment1_kinematics_complete_updated.py` | D-H 参数、正逆解位置误差与雅可比矩阵 |
| 末端路径 | `task2_cartesian_complete.py` | 插值后的关节速度与加速度是否连续 |
| 限位 | `cartesian_space_planning_real_safe.py` | 关节角与限位的余量。规划 CSV 不代表实机回读 |
| 动力学 | `ImpedanceController_original.py` | 末端误差、关节力矩与受扰响应 |

## 无窗口运行 100 步

使用 Python 3.12 和完整仓库副本，在根目录执行 `python -m pip install numpy matplotlib mujoco==3.3.7`。将下列代码另存为 `check_arm.py`，运行 `python check_arm.py`。它从实验二读取场景及 STL 网格，从实验三导入原始控制器，保持初始末端位姿。

```python
from pathlib import Path
from contextlib import chdir
import sys
import numpy as np
import mujoco

root = Path.cwd()
module, = root.rglob("ImpedanceController_original.py")
scene, = root.rglob("scene_torque.xml")
sys.path.insert(0, str(module.parent))
from ImpedanceController_original import MujocoArmSim

with chdir(scene.parent):
    arm = MujocoArmSim(scene.name)
arm.data.qpos[:] = np.deg2rad([15, -25, -70, 0, -70, 60])
mujoco.mj_forward(arm.model, arm.data)
pos, quat = arm.get_ee_pose()
arm.set_target_ee_pos(np.r_[pos, quat])
for _ in range(100):
    arm.step_impedance()
    mujoco.mj_forward(arm.model, arm.data)
assert np.isfinite(arm.data.qpos).all()
assert abs(arm.data.time - 0.1) < 1e-6
print(arm.model.nv, round(arm.data.time, 3))
```

预期打印 `6 0.1`，表示六个自由度、累计仿真 0.1 秒。此检查仅验证模型加载和阻抗控制接口。若同名文件有多个副本，请指定对应的场景与模块路径。

## 对比程序的限制

`compare_pd_impedance.py` 引用的 `ImpedancePreset`、`build_presets` 等接口未随原版控制器提供。仅改文件名无法运行该入口。原版的目标与步进接口分别为 `set_target_ee_pos`、`step_impedance`。跨控制器比较还需要统一机械臂模型、初始位姿、参考输入和时间步长。
