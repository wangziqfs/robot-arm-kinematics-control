"""
task1_joint_space_complete.py

实验任务1：关节空间轨迹插值
=============================
包含四种插值方法：
  1) 线性插值
  2) 三次多项式插值 (Cubic Polynomial)
  3) 五次多项式插值 (Quintic Polynomial)
  4) 梯形速度/抛物线过渡 (LSPB — Linear Segment with Parabolic Blend)

实验内容：
  - 在笛卡尔空间中定义一个矩形轨迹，四个顶点 P1~P4
  - 通过逆运动学 (IK) 计算四个顶点的关节角 q1~q4
  - 对闭合路径 P1→P2→P3→P4→P1 的每一段使用不同插值方法
  - 对比不同插值方法下末端执行器的路径差异
  - 在 MuJoCo 中仿真验证
"""

import roboticstoolbox as rtb
import numpy as np
import matplotlib.pyplot as plt
from spatialmath import SE3
import mujoco
import mujoco.viewer
import time
from mpl_toolkits.mplot3d import Axes3D


# ============================================================
# 公式推导（代码注释中的数学公式）
# ============================================================
"""
┌──────────────────────────────────────────────────────────────┐
│ 一、三次多项式 (Cubic Polynomial)                           │
│                                                              │
│   q(t) = a₀ + a₁·t + a₂·t² + a₃·t³                         │
│                                                              │
│   边界条件：                                                 │
│     q(0)  = q₀,    q(T)  = qf                               │
│     q̇(0)  = v₀,    q̇(T)  = vf                               │
│                                                              │
│   求解：                                                     │
│     a₀ = q₀                                                  │
│     a₁ = v₀                                                  │
│     a₂ = (3(qf-q₀) - (2v₀+vf)T) / T²                        │
│     a₃ = (-2(qf-q₀) + (v₀+vf)T) / T³                        │
│                                                              │
│   当 v₀ = vf = 0 时：                                        │
│     q(t) = q₀ + (qf-q₀)(3(t/T)² - 2(t/T)³)                 │
│                                                              │
├──────────────────────────────────────────────────────────────┤
│ 二、五次多项式 (Quintic Polynomial)                          │
│                                                              │
│   q(t) = a₀ + a₁·t + a₂·t² + a₃·t³ + a₄·t⁴ + a₅·t⁵        │
│                                                              │
│   边界条件：                                                 │
│     q(0)=q₀,  q(T)=qf                                       │
│     q̇(0)=v₀,  q̇(T)=vf                                       │
│     q̈(0)=a₀,  q̈(T)=af                                       │
│                                                              │
│   当 v₀=vf=a₀=af=0 时：                                      │
│     q(t) = q₀ + (qf-q₀)(10(t/T)³ - 15(t/T)⁴ + 6(t/T)⁵)     │
│                                                              │
├──────────────────────────────────────────────────────────────┤
│ 三、LSPB (梯形速度/抛物线过渡)                                │
│                                                              │
│   加速段 (0 ≤ t ≤ ta):                                       │
│     q(t) = q₀ + ½·A·t²                                      │
│   匀速段 (ta ≤ t ≤ T-ta):                                    │
│     q(t) = q₀ + ½·A·ta² + A·ta·(t-ta)                       │
│   减速段 (T-ta ≤ t ≤ T):                                     │
│     q(t) = qf - ½·A·(T-t)²                                  │
│                                                              │
│   其中 ta = α·T，A = (qf-q₀) / (ta(T-ta))                   │
│                                                              │
│   加速度 A = (qf-q₀) / (α(1-α)T²)                            │
│   最大速度 v_max = A·ta = (qf-q₀) / ((1-α)T)                │
└──────────────────────────────────────────────────────────────┘
"""


# ============================================================
# 机械臂模型（带关节限位）
# ============================================================
class RobotArmRTB:
    """基于 roboticstoolbox 的 6 自由度机械臂模型。"""

    # 实物关节限位（度）
    JOINT_UPPER_DEG = np.array([85, 90, 149, 142, 150, 180], dtype=float)
    JOINT_LOWER_DEG = np.array([-85, -90, -149, -142, -180, -180], dtype=float)
    JOINT_UPPER_RAD = np.deg2rad(JOINT_UPPER_DEG)
    JOINT_LOWER_RAD = np.deg2rad(JOINT_LOWER_DEG)

    def __init__(self):
        self.L1 = rtb.DHLink(
            a=0, alpha=np.pi / 2, d=0.10, theta=0,
            qlim=[self.JOINT_LOWER_RAD[0], self.JOINT_UPPER_RAD[0]],
            offset=np.pi
        )
        self.L2 = rtb.DHLink(
            a=0.150, alpha=np.pi, d=0, theta=0,
            qlim=[self.JOINT_LOWER_RAD[1], self.JOINT_UPPER_RAD[1]],
            offset=np.pi / 2
        )
        self.L3 = rtb.DHLink(
            a=0.150, alpha=np.pi, d=0, theta=0,
            qlim=[self.JOINT_LOWER_RAD[2], self.JOINT_UPPER_RAD[2]]
        )
        self.L4 = rtb.DHLink(
            a=0, alpha=-np.pi / 2, d=0.058, theta=0,
            qlim=[self.JOINT_LOWER_RAD[3], self.JOINT_UPPER_RAD[3]],
            offset=-np.pi / 2
        )
        self.L5 = rtb.DHLink(
            a=0, alpha=-np.pi / 2, d=0.080, theta=0,
            qlim=[self.JOINT_LOWER_RAD[4], self.JOINT_UPPER_RAD[4]]
        )
        self.L6 = rtb.DHLink(
            a=0, alpha=0, d=0.042, theta=0,
            qlim=[self.JOINT_LOWER_RAD[5], self.JOINT_UPPER_RAD[5]],
            offset=-np.pi
        )
        self.arm = rtb.DHRobot(
            [self.L1, self.L2, self.L3, self.L4, self.L5, self.L6],
            name='RobotArm'
        )

    def inverse_kinematics(self, T, q0=None):
        if q0 is None:
            q0 = np.zeros(6)
        q_ik = self.arm.ikine_LM(SE3(T), q0=q0)
        return q_ik.q if q_ik.success else None

    def forward_kinematics(self, q):
        """正运动学，返回 SE3 位姿。"""
        return self.arm.fkine(q)


# ============================================================
# MuJoCo 仿真接口
# ============================================================
class MujocoArmSim:
    def __init__(self, model_path='./mujoco_xml/scene_pos.xml'):
        try:
            self.model = mujoco.MjModel.from_xml_path(model_path)
            self.data = mujoco.MjData(self.model)
            self.model.opt.timestep = 0.002
            self.available = True
        except (ValueError, FileNotFoundError) as e:
            print(f"MuJoCo 模型加载失败，跳过仿真: {e}")
            self.available = False


# ============================================================
# 关节空间插值方法
# ============================================================

def linear_joint_interpolation(q_start, q_end, num_points, T=1.0):
    """
    线性插值（匀速）。
    q(t) = q₀ + (qf-q₀)·(t/T)
    """
    q_start = np.asarray(q_start, dtype=float)
    q_end = np.asarray(q_end, dtype=float)
    n_joints = len(q_start)

    t = np.linspace(0, T, num_points)
    q_traj = np.zeros((num_points, n_joints))
    qd_traj = np.zeros((num_points, n_joints))
    qdd_traj = np.zeros((num_points, n_joints))

    for i in range(n_joints):
        delta = q_end[i] - q_start[i]
        q_traj[:, i] = q_start[i] + delta * t / T
        qd_traj[:, i] = delta / T
        # 加速度为零

    return q_traj, qd_traj, qdd_traj


def cubic_joint_interpolation(q_start, q_end, num_points, T=1.0,
                               v0=0.0, vf=0.0):
    """
    三次多项式插值。

    公式: q(t) = a₀ + a₁·t + a₂·t² + a₃·t³

    边界条件: q(0)=q₀, q(T)=qf, q̇(0)=v₀, q̇(T)=vf
    """
    q_start = np.asarray(q_start, dtype=float)
    q_end = np.asarray(q_end, dtype=float)
    n_joints = len(q_start)

    t = np.linspace(0, T, num_points)
    q_traj = np.zeros((num_points, n_joints))
    qd_traj = np.zeros((num_points, n_joints))
    qdd_traj = np.zeros((num_points, n_joints))

    T2 = T * T
    T3 = T2 * T

    for i in range(n_joints):
        delta = q_end[i] - q_start[i]

        # 三次多项式系数
        a0 = q_start[i]
        a1 = v0
        a2 = (3 * delta - (2 * v0 + vf) * T) / T2
        a3 = (-2 * delta + (v0 + vf) * T) / T3

        q_traj[:, i] = a0 + a1 * t + a2 * t ** 2 + a3 * t ** 3
        qd_traj[:, i] = a1 + 2 * a2 * t + 3 * a3 * t ** 2
        qdd_traj[:, i] = 2 * a2 + 6 * a3 * t

    return q_traj, qd_traj, qdd_traj


def quintic_joint_interpolation(q_start, q_end, num_points, T=1.0,
                                 v0=0.0, vf=0.0, a0=0.0, af=0.0):
    """
    五次多项式插值。

    公式: q(t) = a₀ + a₁·t + a₂·t² + a₃·t³ + a₄·t⁴ + a₅·t⁵

    边界条件: q(0)=q₀, q(T)=qf, q̇(0)=v₀, q̇(T)=vf, q̈(0)=a₀, q̈(T)=af
    """
    q_start = np.asarray(q_start, dtype=float)
    q_end = np.asarray(q_end, dtype=float)
    n_joints = len(q_start)

    t = np.linspace(0, T, num_points)
    q_traj = np.zeros((num_points, n_joints))
    qd_traj = np.zeros((num_points, n_joints))
    qdd_traj = np.zeros((num_points, n_joints))

    T2 = T * T
    T3 = T2 * T
    T4 = T3 * T
    T5 = T4 * T

    for i in range(n_joints):
        delta = q_end[i] - q_start[i]

        # 五次多项式系数 (当 v0=vf=a0=af=0 时简化)
        a0_coef = q_start[i]
        a1_coef = v0
        a2_coef = a0 / 2.0
        a3_coef = (20 * delta - (8 * vf + 12 * v0) * T - (3 * a0 - af) * T2) / (2 * T3)
        a4_coef = (30 * (-delta) + (14 * vf + 16 * v0) * T + (3 * a0 - 2 * af) * T2) / (2 * T4)
        a5_coef = (12 * delta - 6 * (vf + v0) * T - (a0 - af) * T2) / (2 * T5)

        q_traj[:, i] = (a0_coef + a1_coef * t + a2_coef * t ** 2 +
                        a3_coef * t ** 3 + a4_coef * t ** 4 + a5_coef * t ** 5)
        qd_traj[:, i] = (a1_coef + 2 * a2_coef * t + 3 * a3_coef * t ** 2 +
                         4 * a4_coef * t ** 3 + 5 * a5_coef * t ** 4)
        qdd_traj[:, i] = (2 * a2_coef + 6 * a3_coef * t + 12 * a4_coef * t ** 2 +
                          20 * a5_coef * t ** 3)

    return q_traj, qd_traj, qdd_traj


def lspb_joint_interpolation(q_start, q_end, num_points, T=1.0, alpha=0.2):
    """
    LSPB — 带抛物线过渡的直线插值（梯形速度）。

    参数:
        alpha: 加减速段占总时间的比例 (0 < alpha < 0.5)

    三个阶段:
        加速段 (0 ≤ t ≤ αT):   q(t) = q₀ + ½·A·t²
        匀速段 (αT ≤ t ≤ T-αT): q(t) = q₀ + ½·A·(αT)² + A·αT·(t-αT)
        减速段 (T-αT ≤ t ≤ T):  q(t) = qf - ½·A·(T-t)²

    其中 A = (qf-q₀) / (α(1-α)T²)
    """
    if not (0 < alpha < 0.5):
        raise ValueError("alpha 必须在 0 和 0.5 之间")

    q_start = np.asarray(q_start, dtype=float)
    q_end = np.asarray(q_end, dtype=float)
    n_joints = len(q_start)

    t = np.linspace(0, T, num_points)
    q_traj = np.zeros((num_points, n_joints))
    qd_traj = np.zeros((num_points, n_joints))
    qdd_traj = np.zeros((num_points, n_joints))

    ta = alpha * T  # 加速段时间

    for i in range(n_joints):
        delta = q_end[i] - q_start[i]

        # 加速度 A
        A = delta / (ta * (T - ta))
        v_max = A * ta

        for j, tj in enumerate(t):
            if tj <= ta:
                # 加速段
                q_traj[j, i] = q_start[i] + 0.5 * A * tj ** 2
                qd_traj[j, i] = A * tj
                qdd_traj[j, i] = A
            elif tj <= T - ta:
                # 匀速段
                q_traj[j, i] = (q_start[i] + 0.5 * A * ta ** 2
                                + v_max * (tj - ta))
                qd_traj[j, i] = v_max
                qdd_traj[j, i] = 0.0
            else:
                # 减速段
                t_remaining = T - tj
                q_traj[j, i] = q_end[i] - 0.5 * A * t_remaining ** 2
                qd_traj[j, i] = A * t_remaining
                qdd_traj[j, i] = -A

    return q_traj, qd_traj, qdd_traj


# ============================================================
# 辅助函数
# ============================================================

def calculate_velocity_acceleration(trajectory, dt):
    """差分法计算速度和加速度，补齐长度使三者一致。"""
    velocity = np.diff(trajectory, axis=0) / dt
    acceleration = np.diff(velocity, axis=0) / dt
    velocity = np.vstack([velocity[0:1, :], velocity])
    acceleration = np.vstack([acceleration[0:1, :], acceleration, acceleration[-1:, :]])
    return velocity, acceleration


def joint_plot(q_traj, qd_traj, qdd_traj, title_prefix="", num_joints=6):
    """绘制关节位置、速度、加速度曲线。"""
    time_seq = np.linspace(0, 1, len(q_traj))

    fig, axes = plt.subplots(3, 1, figsize=(12, 10))

    axes[0].set_title(f"{title_prefix} Joint Position vs Time", fontsize=14)
    axes[0].set_ylabel('Position (rad)', fontsize=12)
    axes[1].set_title(f"{title_prefix} Joint Velocity vs Time", fontsize=14)
    axes[1].set_ylabel('Velocity (rad/s)', fontsize=12)
    axes[2].set_title(f"{title_prefix} Joint Acceleration vs Time", fontsize=14)
    axes[2].set_xlabel('Normalized Time', fontsize=12)
    axes[2].set_ylabel('Acceleration (rad/s²)', fontsize=12)

    for i in range(num_joints):
        axes[0].plot(time_seq, q_traj[:, i], label=f'Joint {i + 1}')
        axes[1].plot(time_seq, qd_traj[:, i], label=f'Joint {i + 1}')
        axes[2].plot(time_seq, qdd_traj[:, i], label=f'Joint {i + 1}')

    for ax in axes:
        ax.legend(loc='upper right')
        ax.grid(True)
    plt.tight_layout()
    plt.show()


def compute_endeffector_path(robot, joint_trajectories):
    """
    正运动学计算末端执行器在 Cartesian 空间中的路径。
    返回 (num_points, 3) 的 xyz 坐标数组。
    """
    positions = []
    for q in joint_trajectories:
        T_mat = robot.forward_kinematics(q)
        positions.append([T_mat.x, T_mat.y, T_mat.z])
    return np.array(positions)


def plot_endeffector_comparison(robot, methods_dict, rectangle_corners_xyz):
    """
    对比不同插值方法下末端执行器的 Cartesian 路径。

    methods_dict: {method_name: joint_trajectory_array}
    rectangle_corners_xyz: 矩形顶点坐标 (4, 3)
    """
    colors = ['b', 'r', 'g', 'm', 'c', 'orange']
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    for idx, (name, q_traj) in enumerate(methods_dict.items()):
        xyz = compute_endeffector_path(robot, q_traj)
        ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2],
                color=colors[idx % len(colors)],
                label=name, linewidth=1.5)

    # 绘制矩形顶点
    corners_closed = np.vstack([rectangle_corners_xyz, rectangle_corners_xyz[0:1]])
    ax.scatter(rectangle_corners_xyz[:, 0],
               rectangle_corners_xyz[:, 1],
               rectangle_corners_xyz[:, 2],
               color='k', s=80, marker='o', label='Vertices (IK targets)')
    ax.plot(corners_closed[:, 0], corners_closed[:, 1], corners_closed[:, 2],
            'k--', alpha=0.3, label='Desired rectangle')

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('End-Effector Path: Joint Space Methods Comparison')
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.show()


def plot_endeffector_vs_desired(robot, q_traj, desired_xyz, title="", color='b'):
    """绘制末端轨迹与期望路径的对比。"""
    actual_xyz = compute_endeffector_path(robot, q_traj)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(actual_xyz[:, 0], actual_xyz[:, 1], actual_xyz[:, 2],
            color=color, linewidth=2, label='Actual end-effector path')
    ax.plot(desired_xyz[:, 0], desired_xyz[:, 1], desired_xyz[:, 2],
            'k--', linewidth=1, label='Desired path (corners)')

    ax.scatter(desired_xyz[0, 0], desired_xyz[0, 1], desired_xyz[0, 2],
               color='r', s=100, marker='*', label='P1 (start)')

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.show()


def plot_single_axis_comparison(methods_dict, axis_idx=0):
    """比较不同方法下某个关节角随时间的变化曲线。"""
    plt.figure(figsize=(10, 6))
    colors = ['b', 'r', 'g', 'm', 'c']

    for idx, (name, q_traj) in enumerate(methods_dict.items()):
        time_seq = np.linspace(0, 1, len(q_traj))
        plt.plot(time_seq, q_traj[:, axis_idx],
                 color=colors[idx % len(colors)],
                 label=name, linewidth=1.5)

    plt.title(f'Joint {axis_idx + 1} Position — Different Methods', fontsize=14)
    plt.xlabel('Normalized Time', fontsize=12)
    plt.ylabel('Joint Angle (rad)', fontsize=12)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def concatenate_trajectories(segments):
    """
    拼接多个轨迹段。
    segments: [(q_traj, qd_traj, qdd_traj), ...]
    去除段间重复点（第一段的第一个点保留）。
    """
    all_q = [segments[0][0]]
    all_qd = [segments[0][1]]
    all_qdd = [segments[0][2]]

    for i in range(1, len(segments)):
        all_q.append(segments[i][0][1:])  # 去掉第一个重复点
        all_qd.append(segments[i][1][1:])
        all_qdd.append(segments[i][2][1:])

    return (np.vstack(all_q), np.vstack(all_qd), np.vstack(all_qdd))


def run_mujoco_simulation(robot_mj, joint_trajectories, valid_xyz=None):
    """在 MuJoCo 中运行轨迹仿真，可选显示末端轨迹点。"""
    if not robot_mj.available:
        print("MuJoCo 不可用，跳过仿真。")
        return

    print("启动 MuJoCo 仿真...")
    with mujoco.viewer.launch_passive(robot_mj.model, robot_mj.data) as viewer:
        viewer.sync()

        while viewer.is_running():
            # 清空并绘制轨迹点
            if valid_xyz is not None:
                viewer.user_scn.ngeom = 0
                max_geom = min(len(valid_xyz),
                               getattr(viewer.user_scn, "maxgeom", len(valid_xyz)))
                for i in range(max_geom):
                    mujoco.mjv_initGeom(
                        viewer.user_scn.geoms[i],
                        type=mujoco.mjtGeom.mjGEOM_SPHERE,
                        size=[0.004, 0, 0],
                        pos=valid_xyz[i],
                        mat=np.eye(3).flatten(),
                        rgba=np.array([1, 0, 0, 0.5])
                    )
                viewer.user_scn.ngeom = max_geom

            # 驱动机械臂
            for i in range(len(joint_trajectories)):
                if not viewer.is_running():
                    break
                robot_mj.data.qpos[:6] = joint_trajectories[i]
                mujoco.mj_step(robot_mj.model, robot_mj.data)
                viewer.sync()
                time.sleep(0.03)


# ============================================================
# 主程序
# ============================================================
if __name__ == '__main__':
    robot = RobotArmRTB()
    robot_mj = MujocoArmSim()

    # ==========================================
    # 1. 定义矩形轨迹顶点（笛卡尔空间）
    # ==========================================
    z_h = 0.28  # 轨迹高度
    # 矩形尺寸：0.16 × 0.14 m
    rect_corners = [
        SE3(0.08, 0.06, z_h) * SE3.Rx(0),   # P1: 左下
        SE3(0.24, 0.06, z_h) * SE3.Rx(0),   # P2: 右下
        SE3(0.24, 0.20, z_h) * SE3.Rx(0),   # P3: 右上
        SE3(0.08, 0.20, z_h) * SE3.Rx(0),   # P4: 左上
    ]

    rect_xyz = np.array([p.t for p in rect_corners])  # (4, 3)

    print("=" * 60)
    print("实验任务 1：关节空间轨迹插值")
    print("=" * 60)
    print(f"\n矩形顶点坐标:")
    for i, xyz in enumerate(rect_xyz):
        print(f"  P{i + 1}: ({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f}) m")

    # ==========================================
    # 2. 逆运动学 → 关节角
    # ==========================================
    print("\n正在计算四个顶点的逆运动学...")
    joint_angles = []
    q_prev = np.zeros(6)

    for i, pose in enumerate(rect_corners):
        q = robot.inverse_kinematics(pose, q0=q_prev)
        if q is None:
            raise RuntimeError(f"顶点 P{i + 1} 逆运动学无解！")
        joint_angles.append(q)
        q_prev = q
        print(f"  P{i + 1}: q = {np.rad2deg(q).round(2)} deg")

    # 闭合路径需要的序列：P1→P2→P3→P4→P1
    # 对应关节角索引: 0→1→2→3→0
    corner_indices = [0, 1, 2, 3, 0]
    q_path = [joint_angles[i] for i in corner_indices]

    # ==========================================
    # 3. 参数设置
    # ==========================================
    POINTS_PER_SEGMENT = 80   # 每段插值点数
    T_SEGMENT = 2.0           # 每段时长 (s)

    # ==========================================
    # 场景 A: 四种方法各自跑完整条闭合路径（各段用相同方法）
    # ==========================================
    print("\n" + "=" * 60)
    print("场景 A: 各方法独立跑完整条闭合路径")
    print("=" * 60)

    methods_generators = {
        'Linear': lambda qs, qe: linear_joint_interpolation(qs, qe, POINTS_PER_SEGMENT, T_SEGMENT),
        'Cubic':  lambda qs, qe: cubic_joint_interpolation(qs, qe, POINTS_PER_SEGMENT, T_SEGMENT),
        'Quintic': lambda qs, qe: quintic_joint_interpolation(qs, qe, POINTS_PER_SEGMENT, T_SEGMENT),
        'LSPB':   lambda qs, qe: lspb_joint_interpolation(qs, qe, POINTS_PER_SEGMENT, T_SEGMENT, alpha=0.2),
    }

    all_trajectories = {}

    for method_name, gen_func in methods_generators.items():
        segments = []
        for seg_idx in range(len(q_path) - 1):
            seg = gen_func(q_path[seg_idx], q_path[seg_idx + 1])
            segments.append(seg)

        q_all, qd_all, qdd_all = concatenate_trajectories(segments)
        all_trajectories[method_name] = q_all

        print(f"\n  {method_name}:")
        print(f"    总点数: {len(q_all)}")
        q_min_deg = np.rad2deg(np.min(q_all, axis=0))
        q_max_deg = np.rad2deg(np.max(q_all, axis=0))
        for j in range(6):
            print(f"    Joint {j + 1}: [{q_min_deg[j]:.1f}, {q_max_deg[j]:.1f}] deg")

    # ==========================================
    # 4. 绘制末端轨迹对比
    # ==========================================
    print("\n正在绘制末端轨迹对比图...")
    plot_endeffector_comparison(robot, all_trajectories, rect_xyz)

    # ==========================================
    # 5. 绘制单个关节对比
    # ==========================================
    plot_single_axis_comparison(all_trajectories, axis_idx=0)
    plot_single_axis_comparison(all_trajectories, axis_idx=2)

    # ==========================================
    # 6. 场景 B: 不同段用不同插值方法
    # ==========================================
    print("\n" + "=" * 60)
    print("场景 B: 每段使用不同插值方法")
    print("=" * 60)
    print("  P1→P2: LSPB (alpha=0.2)")
    print("  P2→P3: Cubic")
    print("  P3→P4: Quintic")
    print("  P4→P1: LSPB (alpha=0.3)")

    mixed_segments = [
        lspb_joint_interpolation(q_path[0], q_path[1], POINTS_PER_SEGMENT, T_SEGMENT, alpha=0.2),
        cubic_joint_interpolation(q_path[1], q_path[2], POINTS_PER_SEGMENT, T_SEGMENT),
        quintic_joint_interpolation(q_path[2], q_path[3], POINTS_PER_SEGMENT, T_SEGMENT),
        lspb_joint_interpolation(q_path[3], q_path[4], POINTS_PER_SEGMENT, T_SEGMENT, alpha=0.3),
    ]

    q_mixed, qd_mixed, qdd_mixed = concatenate_trajectories(mixed_segments)

    # 绘制混合方法的关节曲线
    joint_plot(q_mixed, qd_mixed, qdd_mixed,
               title_prefix="[Mixed Methods]")

    # 绘制混合方法的末端轨迹
    rect_xyz_closed = np.vstack([rect_xyz, rect_xyz[0:1]])
    plot_endeffector_vs_desired(robot, q_mixed, rect_xyz_closed,
                                title="Mixed Methods: End-Effector Path (Joint Space)",
                                color='m')

    # ==========================================
    # 7. 额外形状：三角形
    # ==========================================
    print("\n" + "=" * 60)
    print("额外形状：三角形轨迹")
    print("=" * 60)

    tri_corners = [
        SE3(0.10, 0.06, z_h) * SE3.Rx(0),   # T1
        SE3(0.24, 0.06, z_h) * SE3.Rx(0),   # T2
        SE3(0.17, 0.22, z_h) * SE3.Rx(0),   # T3
    ]

    tri_xyz = np.array([p.t for p in tri_corners])
    print("三角形顶点:")
    for i, xyz in enumerate(tri_xyz):
        print(f"  T{i + 1}: ({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f}) m")

    # IK
    tri_joints = []
    q_prev = np.zeros(6)
    for pose in tri_corners:
        q = robot.inverse_kinematics(pose, q0=q_prev)
        if q is None:
            raise RuntimeError(f"三角形顶点逆运动学无解！")
        tri_joints.append(q)
        q_prev = q

    # 闭合轨迹：T1→T2→T3→T1，使用不同的方法
    tri_path_idx = [0, 1, 2, 0]
    tri_q_path = [tri_joints[i] for i in tri_path_idx]

    tri_segments = [
        lspb_joint_interpolation(tri_q_path[0], tri_q_path[1], POINTS_PER_SEGMENT, T_SEGMENT, alpha=0.2),
        cubic_joint_interpolation(tri_q_path[1], tri_q_path[2], POINTS_PER_SEGMENT, T_SEGMENT),
        quintic_joint_interpolation(tri_q_path[2], tri_q_path[3], POINTS_PER_SEGMENT, T_SEGMENT),
    ]

    tri_q_all, tri_qd_all, tri_qdd_all = concatenate_trajectories(tri_segments)

    plot_endeffector_vs_desired(robot, tri_q_all,
                                np.vstack([tri_xyz, tri_xyz[0:1]]),
                                title="Triangle: End-Effector Path (Joint Space)",
                                color='g')

    # ==========================================
    # 8. MuJoCo 仿真
    # ==========================================
    print("\n" + "=" * 60)
    print("MuJoCo 仿真")
    print("=" * 60)

    # 选择一种轨迹进行仿真（混合方法）
    run_mujoco_simulation(robot_mj, q_mixed, valid_xyz=rect_xyz)

    # 如果用户想切换其他轨迹，可以取消下面的注释
    # run_mujoco_simulation(robot_mj, all_trajectories['Cubic'], valid_xyz=rect_xyz)

    print("\n实验完成！")
    print("=" * 60)
    print("讨论要点:")
    print("1. 关节空间插值的末端路径不是直线——对比图清晰可见")
    print("2. Linear 方法在顶点处速度突变，加速度无穷大（理论上）")
    print("3. Cubic 方法位置连续、速度连续，但加速度在端点可能不连续")
    print("4. Quintic 方法位置/速度/加速度均连续，是最平滑的方案")
    print("5. LSPB 方法有匀速段，适合需要恒定速度的应用场景")
    print("6. 若需全程速度平滑，应使用非零的边界速度 v0/vf，使段间速度连续")
    print("=" * 60)
