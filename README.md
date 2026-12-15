# 6-DoF 机械臂运动学、轨迹规划与控制仿真

基于 **Python + Robotics Toolbox (roboticstoolbox-python) + MuJoCo** 的六自由度机械臂课程实验合集，覆盖运动学建模与验证、关节/笛卡尔空间轨迹规划、以及 PD 位置控制与阻抗控制对比。

## 项目内容

### HW1：运动建模与仿真基础

| 文件 | 说明 |
| --- | --- |
| `hw1曲凡舒23211162/environment_test.py` | Robotics Toolbox 与 MuJoCo 环境搭建与建模测试、PUMA560 D-H 参数 |
| `hw1曲凡舒23211162/HW-曲凡舒-23211162-运动建模与仿真报告last.docx` | 运动建模与仿真报告 |
| `hw1曲凡舒23211162/*.mp4` | 仿真演示视频 |

### 实验一：机械臂运动学（正/逆运动学与微分运动学）

| 文件 | 说明 |
| --- | --- |
| `曲凡舒23211162-实验一/experiment1_kinematics_complete_updated.py` | 主程序：正运动学验证、逆运动学求解、雅可比矩阵与微分运动学、矩形轨迹跟踪 |
| `曲凡舒23211162-实验一/机械臂模型及测试代码 - 副本/level1_Kinematics.py`、`level2_Kinematics.py` | 分阶段运动学实验脚本 |
| `曲凡舒23211162-实验一/机械臂模型及测试代码 - 副本/mjmodel.xml` | 六自由度机械臂 MuJoCo 模型 |
| `曲凡舒23211162-实验一/曲凡舒-23211162-实验1_机器臂运动学.docx` | 实验报告 |
| `曲凡舒23211162-实验一/实验一演示.mp4` | 演示视频 |

主要内容：
- 用 D-H 参数在 Robotics Toolbox 中建立 6-DoF 机械臂模型，并与 MuJoCo 模型交叉验证正运动学结果
- 逆运动学求解（解析/数值多解）与位置误差检查
- 雅可比矩阵计算、末端线速度/角速度分析
- 连续轨迹逆解与 MuJoCo 仿真

### 实验二：轨迹规划（关节空间与笛卡尔空间）

| 文件 | 说明 |
| --- | --- |
| `23211162-曲凡舒-实验2轨迹规划推导与仿真/task1_joint_space_complete.py` | 关节空间插值：线性、三次多项式、五次多项式、LSPB 抛物线过渡 |
| `23211162-曲凡舒-实验2轨迹规划推导与仿真/task2_cartesian_complete.py` | 笛卡尔空间插值：直线、LSPB 直线、SE3 位姿、两点/三点圆弧插值 |
| `23211162-曲凡舒-实验2轨迹规划推导与仿真/joint_space_planning.py`、`cartesian_space_planning_real_safe.py` | 轨迹规划脚本（含实物关节限位与安全裕度约束） |
| `23211162-曲凡舒-实验2轨迹规划推导与仿真/mujoco_xml/` | 位置/速度/力矩驱动的 MuJoCo 模型与场景 |
| `23211162-曲凡舒-实验2轨迹规划推导与仿真/曲凡舒23211162实验2_机器臂轨迹规划建模与仿真实验报告.docx` | 实验报告 |
| `23211162-曲凡舒-实验2轨迹规划推导与仿真/*.mp4` | 插值轨迹仿真视频 |

主要内容：
- 定义矩形路径顶点，通过逆运动学得到关节角，对每段分别使用线性/三次/五次多项式/LSPB 插值
- 对比不同插值方法的末端路径、速度与加速度特性
- 笛卡尔空间直线与圆弧轨迹生成、SE3 位姿插值，并转换到关节空间在 MuJoCo 中仿真

### 实验三：PD 位置控制与阻抗控制

| 文件 | 说明 |
| --- | --- |
| `曲凡舒23211162实验三/PD_Control_demo_original.py` | PUMA560 关节空间计算力矩 PD 控制（轨迹跟踪） |
| `曲凡舒23211162实验三/ImpedanceController_original.py` | 基于 MuJoCo 的 6-DoF 机械臂笛卡尔空间阻抗控制 |
| `曲凡舒23211162实验三/compare_pd_impedance.py` | PD 位置控制 vs 阻抗控制的定量对比脚本（位置误差、力矩幅值、稳态误差、调节时间等） |
| `曲凡舒23211162实验三/实验3_23211162曲凡舒.docx` | 实验报告 |
| `曲凡舒23211162实验三/机器人实验三.mp4` | 演示视频 |

运行对比实验：

```bash
python compare_pd_impedance.py
python compare_pd_impedance.py --duration 6 --offset 0.08
```

## 环境依赖

- Python 3.9+
- `numpy`、`matplotlib`、`spatialmath`
- `roboticstoolbox-python`
- `mujoco`（包含 `mujoco.viewer`）

```bash
pip install numpy matplotlib spatialmath roboticstoolbox-python mujoco
```

## 说明

- 仓库未包含本地虚拟环境 `.venv/` 及 MuJoCo 编译产物 `*.mjb`，均可由源码与 `mjmodel.xml` 重新生成。
- 实验二脚本使用其目录下的 `mujoco_xml/` 模型，运行时请保持目录结构一致；实验三的 `compare_pd_impedance.py` 默认相对当前目录读取 `./mujoco_xml/scene_torque.xml`，可通过 `--model` 参数指定模型路径。
