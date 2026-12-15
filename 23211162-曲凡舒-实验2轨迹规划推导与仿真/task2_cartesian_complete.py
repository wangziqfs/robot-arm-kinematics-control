"""
task2_cartesian_complete.py

实验任务2：笛卡尔空间轨迹插值
=============================
包含插值方法：
  1) 笛卡尔空间直线插值 (Linear)
  2) 带抛物线过渡的直线插值 (LSPB)
  3) SE3 位姿插值 (位置线性 + 姿态 SO3 插值)
  4) 笛卡尔空间圆弧插值 — 起点+终点+圆心 (XY 平面)
  5) 笛卡尔空间圆弧插值 — 三点确定圆弧 (通用 3D)

实验内容：
  - 直线插值：给定起点和终点，生成笛卡尔空间轨迹点
  - 圆弧插值：给定三个点，计算圆弧轨迹点
  - 多种形状轨迹：正方形、矩形、三角形
  - 对每条轨迹做逆运动学求解 → 在 MuJoCo 中仿真
  - 绘制末端执行器轨迹
"""

import roboticstoolbox as rtb
import numpy as np
import matplotlib.pyplot as plt
from spatialmath import SE3, SO3
import mujoco
import mujoco.viewer
import time
from mpl_toolkits.mplot3d import Axes3D


# ============================================================
# 机械臂模型
# ============================================================
class RobotArmRTB:
    def __init__(self):
        self.L1 = rtb.DHLink(
            a=0, alpha=np.pi / 2, d=0.10, theta=0,
            qlim=[-np.pi / 2, np.pi / 2], offset=np.pi
        )
        self.L2 = rtb.DHLink(
            a=0.150, alpha=np.pi, d=0, theta=0, offset=np.pi / 2
        )
        self.L3 = rtb.DHLink(a=0.150, alpha=np.pi, d=0, theta=0)
        self.L4 = rtb.DHLink(
            a=0, alpha=-np.pi / 2, d=0.058, theta=0, offset=-np.pi / 2
        )
        self.L5 = rtb.DHLink(a=0, alpha=-np.pi / 2, d=0.080, theta=0)
        self.L6 = rtb.DHLink(a=0, alpha=0, d=0.042, theta=0, offset=-np.pi)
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
        return self.arm.fkine(q)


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
# 笛卡尔空间插值方法
# ============================================================

def cartesian_linear_interpolation(start_pos, end_pos, num_points):
    """
    笛卡尔空间直线插值。
    对 xyz 位置进行线性插值，不处理姿态。
    """
    start_pos = np.array(start_pos)
    end_pos = np.array(end_pos)

    x_vals = np.linspace(start_pos[0], end_pos[0], num_points)
    y_vals = np.linspace(start_pos[1], end_pos[1], num_points)
    z_vals = np.linspace(start_pos[2], end_pos[2], num_points)

    return np.vstack([x_vals, y_vals, z_vals]).T


def cartesian_linear_interpolation_with_parabolic_transition(
        start_pos, end_pos, num_points, alpha=0.1):
    """
    带抛物线过渡的笛卡尔空间直线插值。
    alpha 表示加减速段占总时间的比例。
    """
    if not (0 < alpha < 0.5):
        raise ValueError("alpha 必须在 0 和 0.5 之间")

    start_pos = np.array(start_pos)
    end_pos = np.array(end_pos)

    T = 1.0
    t_a = alpha * T
    A = 1 / (2 * (t_a - t_a ** 2))

    t = np.linspace(0, T, num_points)
    s = np.zeros(num_points)

    for i, ti in enumerate(t):
        if ti <= t_a:
            s[i] = A * ti ** 2
        elif ti <= T - t_a:
            s[i] = A * t_a ** 2 + (2 * A * t_a) * (ti - t_a)
        else:
            s[i] = 1 - A * (T - ti) ** 2

    return start_pos + s[:, np.newaxis] * (end_pos - start_pos)


def cartesian_se3_interpolation(start_pose, end_pose, num_points):
    """
    基于 SE3 变换矩阵的笛卡尔空间直线插值。
    平移部分线性插值，旋转部分 SO3 球面插值。
    """
    start_pose = SE3(start_pose)
    end_pose = SE3(end_pose)

    t = np.linspace(0, 1, num_points)
    start_trans = start_pose.t
    end_trans = end_pose.t
    start_rot = SO3(start_pose.R)
    end_rot = SO3(end_pose.R)

    trajectory = []
    for ti in t:
        trans = (1 - ti) * start_trans + ti * end_trans
        rot = start_rot.interp(end_rot, ti)
        trajectory.append(SE3(trans) * SE3(rot))

    return trajectory


# ============================================================
# 圆弧插值 — 起点+终点+圆心 (XY 平面)
# ============================================================

def cartesian_arc_interpolation(start_pos, end_pos, center_pos, num_points):
    """
    笛卡尔空间圆弧插值（XY 平面，z 保持不变）。
    """
    start_pos = np.array(start_pos)
    end_pos = np.array(end_pos)
    center_pos = np.array(center_pos)

    radius = np.linalg.norm(start_pos - center_pos)

    start_vec = start_pos - center_pos
    end_vec = end_pos - center_pos

    angle_start = np.arctan2(start_vec[1], start_vec[0])
    angle_end = np.arctan2(end_vec[1], end_vec[0])

    if angle_end < angle_start:
        angle_end += 2 * np.pi

    angles = np.linspace(angle_start, angle_end, num_points)

    return np.array([
        [
            radius * np.cos(a) + center_pos[0],
            radius * np.sin(a) + center_pos[1],
            start_pos[2]
        ]
        for a in angles
    ])


# ============================================================
# 圆弧插值 — 三点确定圆弧 (通用 3D)
# ============================================================

def circle_center_from_3_points(p1, p2, p3):
    """
    计算三维空间中过三点的圆心。

    原理：圆心 O 满足：
      (O-P1)·(P2-P1) = |P2-P1|²/2  (AB 中垂线)
      (O-P1)·(P3-P1) = |P3-P1|²/2  (AC 中垂线)
      (O-P1)·n = 0                  (在平面内，n 为法向量)
    """
    p1, p2, p3 = np.asarray(p1, dtype=float), np.asarray(p2, dtype=float), np.asarray(p3, dtype=float)

    v1 = p2 - p1
    v2 = p3 - p1
    n = np.cross(v1, v2)

    n2 = np.dot(n, n)
    if n2 < 1e-12:
        raise ValueError("三点共线，无法确定圆弧。")

    # 求解 3×3 线性方程组
    M = np.vstack([v1, v2, n]).T  # (3, 3)
    b = np.array([np.dot(v1, v1) / 2, np.dot(v2, v2) / 2, 0.0])

    center_offset = np.linalg.solve(M, b)
    return p1 + center_offset


def cartesian_arc_interpolation_3points(p1, p2, p3, num_points):
    """
    笛卡尔空间三点圆弧插值（通用 3D）。

    p1 → 起点
    p2 → 弧上中间点
    p3 → 终点

    返回 (num_points, 3) 的轨迹点。
    """
    p1, p2, p3 = np.asarray(p1, dtype=float), np.asarray(p2, dtype=float), np.asarray(p3, dtype=float)

    # 圆心和半径
    center = circle_center_from_3_points(p1, p2, p3)
    radius = np.linalg.norm(p1 - center)

    # 从圆心指向各点的向量
    v1 = p1 - center
    v2 = p2 - center
    v3 = p3 - center

    # 平面法向量 (归一化)
    n = np.cross(v1, v3)
    n_norm = np.linalg.norm(n)
    if n_norm < 1e-12:
        # p1 和 p3 在同一直线上，用 v1×v2 作为法向量
        n = np.cross(v1, v2)
        n_norm = np.linalg.norm(n)
    n = n / n_norm

    # 在平面内建立正交基: u1 (沿 v1 方向), u2 (垂直于 u1 在平面内)
    u1 = v1 / radius
    u2 = np.cross(n, u1)

    # p 点在基 {u1, u2} 下的角度
    def angle_in_plane(v):
        cos_a = np.dot(v, u1) / radius
        sin_a = np.dot(v, u2) / radius
        return np.arctan2(sin_a, cos_a)

    ang1 = angle_in_plane(v1)  # ≈ 0
    ang3 = angle_in_plane(v3)
    ang2 = angle_in_plane(v2)

    # 确定圆弧方向：从 ang1 到 ang3，经过 ang2
    # 计算从 ang1 到 ang3 且经过 ang2 的有符号角度范围
    dtheta = ang3 - ang1

    # 调整 dtheta，使 ang2 落在 [ang1, ang1+dtheta] 区间内
    if dtheta > 0:
        # ang3 在 ang1 逆时针方向
        mid = (ang1 + ang3) / 2  # 几何中点角度
        if not (ang1 <= ang2 <= ang3):
            # p2 不在中间，走另一条路
            dtheta = dtheta - 2 * np.pi
    else:
        # ang3 在 ang1 顺时针方向
        if not (ang3 <= ang2 <= ang1):
            dtheta = dtheta + 2 * np.pi

    # 生成轨迹点
    angles = np.linspace(ang1, ang1 + dtheta, num_points)
    trajectory = np.array([
        center + radius * (u1 * np.cos(a) + u2 * np.sin(a))
        for a in angles
    ])

    return trajectory


# ============================================================
# 闭合轨迹生成
# ============================================================

def generate_closed_se3_trajectory(pose_list, points_per_edge):
    """
    生成闭合 SE3 轨迹。
    pose_list: [P1, P2, ..., Pn, P1] — 首尾相同
    points_per_edge: 每条边的插值点数
    """
    full_trajectory = []
    for i in range(len(pose_list) - 1):
        segment = cartesian_se3_interpolation(pose_list[i], pose_list[i + 1], points_per_edge)
        if i > 0:
            segment = segment[1:]  # 去重
        full_trajectory.extend(segment)
    return full_trajectory


# ============================================================
# 辅助函数
# ============================================================

def compute_endeffector_path(robot, joint_trajectories):
    """正运动学计算末端路径。"""
    positions = []
    for q in joint_trajectories:
        T_mat = robot.forward_kinematics(q)
        positions.append([T_mat.x, T_mat.y, T_mat.z])
    return np.array(positions)


def plot_cartesian_trajectory(xyz_traj, vertices_xyz=None, title=""):
    """绘制笛卡尔空间轨迹。"""
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(xyz_traj[:, 0], xyz_traj[:, 1], xyz_traj[:, 2], 'b-', linewidth=1.5, label='Cartesian trajectory')

    if vertices_xyz is not None:
        ax.scatter(vertices_xyz[:, 0], vertices_xyz[:, 1], vertices_xyz[:, 2],
                   color='r', s=60, marker='o', label='Key points')

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.show()


def compute_and_plot_joint_trajectory(robot, se3_traj, title=""):
    """对 SE3 轨迹做 IK，绘制关节角曲线和末端路径。"""
    joint_trajectories = []
    valid_xyz = []
    q_prev = np.zeros(6)

    for idx, pose in enumerate(se3_traj):
        q = robot.inverse_kinematics(pose, q0=q_prev)
        if q is not None:
            joint_trajectories.append(q)
            q_prev = q
        else:
            joint_trajectories.append(q_prev.copy())
        valid_xyz.append([pose.x, pose.y, pose.z])

    joint_trajectories = np.array(joint_trajectories)
    valid_xyz = np.array(valid_xyz)

    # 关节角曲线
    time_seq = np.linspace(0, 1, len(joint_trajectories))
    fig, axes = plt.subplots(3, 1, figsize=(12, 9))

    axes[0].set_title(f"{title} — Joint Position", fontsize=14)
    axes[0].set_ylabel('Position (rad)')
    axes[1].set_title(f"{title} — Joint Velocity (diff)", fontsize=14)
    axes[1].set_ylabel('Velocity (rad/s)')
    axes[2].set_title(f"{title} — Joint Acceleration (diff)", fontsize=14)
    axes[2].set_xlabel('Normalized Time')
    axes[2].set_ylabel('Acceleration (rad/s²)')

    vel = np.diff(joint_trajectories, axis=0) / (1.0 / (len(joint_trajectories) - 1))
    vel = np.vstack([vel[0:1, :], vel])
    acc = np.diff(vel, axis=0) / (1.0 / (len(joint_trajectories) - 1))
    # 保持 acc 与 time_seq 长度一致（与 joint_trajectories 对齐）
    acc = np.vstack([acc[0:1, :], acc])

    for i in range(6):
        axes[0].plot(time_seq, joint_trajectories[:, i], label=f'J{i + 1}')
        axes[1].plot(time_seq, vel[:, i], label=f'J{i + 1}')
        axes[2].plot(time_seq, acc[:, i], label=f'J{i + 1}')

    for ax in axes:
        ax.legend(loc='upper right')
        ax.grid(True)
    plt.tight_layout()
    plt.show()

    return joint_trajectories, valid_xyz


def run_mujoco_simulation(robot_mj, joint_trajectories, valid_xyz=None):
    """MuJoCo 仿真。"""
    if not robot_mj.available:
        print("MuJoCo 不可用，跳过仿真。")
        return

    print("启动 MuJoCo 仿真...")
    with mujoco.viewer.launch_passive(robot_mj.model, robot_mj.data) as viewer:
        viewer.sync()

        while viewer.is_running():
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
    z_h = 0.28
    points_per_edge = 50

    print("=" * 60)
    print("实验任务 2：笛卡尔空间轨迹插值")
    print("=" * 60)

    # ==========================================
    # 实验 1: 笛卡尔空间直线插值
    # ==========================================
    print("\n" + "-" * 60)
    print("实验 1: 直线插值")
    print("-" * 60)

    start_pos = np.array([0.08, 0.08, z_h])
    end_pos = np.array([0.24, 0.20, z_h + 0.03])

    # 普通直线插值
    linear_traj = cartesian_linear_interpolation(start_pos, end_pos, num_points=80)
    plot_cartesian_trajectory(linear_traj,
                              vertices_xyz=np.vstack([start_pos, end_pos]),
                              title="Cartesian Linear Interpolation")

    # 带抛物线过渡的直线插值
    lspb_traj = cartesian_linear_interpolation_with_parabolic_transition(
        start_pos, end_pos, num_points=80, alpha=0.15)

    # 对比两种直线插值
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), subplot_kw={'projection': '3d'})

    ax1.plot(linear_traj[:, 0], linear_traj[:, 1], linear_traj[:, 2], 'b-')
    ax1.scatter(*start_pos, color='g', s=80, marker='o')
    ax1.scatter(*end_pos, color='r', s=80, marker='o')
    ax1.set_title('Linear (uniform speed)')
    ax1.set_xlabel('X'); ax1.set_ylabel('Y'); ax1.set_zlabel('Z')
    ax1.grid(True)

    ax2.plot(lspb_traj[:, 0], lspb_traj[:, 1], lspb_traj[:, 2], 'm-')
    ax2.scatter(*start_pos, color='g', s=80, marker='o')
    ax2.scatter(*end_pos, color='r', s=80, marker='o')
    ax2.set_title('Linear with Parabolic Blend')
    ax2.set_xlabel('X'); ax2.set_ylabel('Y'); ax2.set_zlabel('Z')
    ax2.grid(True)

    plt.tight_layout()
    plt.show()

    # 绘制速度对比
    def trajectory_speed(traj):
        diff = np.diff(traj, axis=0)
        return np.sqrt(np.sum(diff ** 2, axis=1))

    linear_speed = trajectory_speed(linear_traj)
    lspb_speed = trajectory_speed(lspb_traj)

    plt.figure(figsize=(10, 4))
    plt.plot(linear_speed, 'b-', label='Linear (constant speed)')
    plt.plot(lspb_speed, 'm-', label='LSPB (smooth acceleration)')
    plt.xlabel('Step')
    plt.ylabel('Speed (m/step)')
    plt.title('Speed Comparison: Linear vs LSPB')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ==========================================
    # 实验 2: 笛卡尔空间圆弧插值
    # ==========================================
    print("\n" + "-" * 60)
    print("实验 2: 三点圆弧插值")
    print("-" * 60)

    # 在 XY 平面内定义弧形轨迹的三个点
    arc_p1 = np.array([0.08, 0.15, z_h])
    arc_p2 = np.array([0.16, 0.22, z_h + 0.02])  # 弧上中间点（略高）
    arc_p3 = np.array([0.24, 0.15, z_h])

    arc_points_method2 = cartesian_arc_interpolation_3points(
        arc_p1, arc_p2, arc_p3, num_points=60)

    plot_cartesian_trajectory(arc_points_method2,
                              vertices_xyz=np.vstack([arc_p1, arc_p2, arc_p3]),
                              title="3-Point Arc Interpolation (3D)")

    # 如果三点在 XY 平面内，也可以用圆心法
    center_xy = np.array([0.16, 0.15, z_h])
    arc_points_method1 = cartesian_arc_interpolation(
        arc_p1, arc_p3, center_xy, num_points=60)

    plot_cartesian_trajectory(arc_points_method1,
                              vertices_xyz=np.vstack([arc_p1, arc_p3, center_xy]),
                              title="Arc Interpolation (center-based, XY plane)")

    # ==========================================
    # 实验 3: SE3 插值 — 正方形轨迹
    # ==========================================
    print("\n" + "-" * 60)
    print("实验 3: SE3 插值 — 正方形轨迹")
    print("-" * 60)

    square_poses = [
        SE3(0.08, 0.08, z_h) * SE3.Rx(0),
        SE3(0.20, 0.08, z_h) * SE3.Rx(0),
        SE3(0.20, 0.20, z_h) * SE3.Rx(0),
        SE3(0.08, 0.20, z_h) * SE3.Rx(0),
        SE3(0.08, 0.08, z_h) * SE3.Rx(0)
    ]

    se3_traj = generate_closed_se3_trajectory(square_poses, points_per_edge)
    square_xyz = np.array([pose.t for pose in se3_traj])
    square_vertices_xyz = np.array([pose.t for pose in square_poses])

    plot_cartesian_trajectory(square_xyz, square_vertices_xyz,
                              title="Square Trajectory (SE3 Interpolation)")

    # IK 求关节角
    print("正在求解正方形轨迹的逆运动学...")
    joint_square, xyz_square = compute_and_plot_joint_trajectory(
        robot, se3_traj, title="Square")

    # ==========================================
    # 实验 4: SE3 插值 — 三角形轨迹
    # ==========================================
    print("\n" + "-" * 60)
    print("实验 4: SE3 插值 — 三角形轨迹")
    print("-" * 60)

    tri_poses = [
        SE3(0.10, 0.08, z_h) * SE3.Rx(0),
        SE3(0.24, 0.08, z_h) * SE3.Rx(0),
        SE3(0.17, 0.22, z_h) * SE3.Rx(0),
        SE3(0.10, 0.08, z_h) * SE3.Rx(0)
    ]

    tri_se3_traj = generate_closed_se3_trajectory(tri_poses, points_per_edge)
    tri_xyz = np.array([pose.t for pose in tri_se3_traj])
    tri_vertices_xyz = np.array([pose.t for pose in tri_poses])

    plot_cartesian_trajectory(tri_xyz, tri_vertices_xyz,
                              title="Triangle Trajectory (SE3 Interpolation)")

    print("正在求解三角形轨迹的逆运动学...")
    joint_tri, xyz_tri = compute_and_plot_joint_trajectory(
        robot, tri_se3_traj, title="Triangle")

    # ==========================================
    # 实验 5: 混合形状 — 在 MuJoCo 中仿真
    # ==========================================
    print("\n" + "-" * 60)
    print("实验 5: MuJoCo 仿真")
    print("-" * 60)

    print("在 MuJoCo 中显示正方形轨迹...")
    run_mujoco_simulation(robot_mj, joint_square, valid_xyz=square_vertices_xyz)

    # ==========================================
    # 实验 6: 对比关节空间 vs 笛卡尔空间插值
    # ==========================================
    print("\n" + "-" * 60)
    print("实验 6: 关节空间 vs 笛卡尔空间插值 对比")
    print("-" * 60)
    """
    关键区别：
    - 关节空间插值：对关节角直接插值，计算简单，但末端路径不可控（非直线）
    - 笛卡尔空间插值：对末端位置/姿态插值，路径可控（直线），但需要 IK 且可能无解

    这里用正方形轨迹对比两种方式：
    a) 笛卡尔空间：顶点之间直线插值 + IK → 关节角（已在上面完成）
    b) 关节空间：顶点 IK → 关节角之间线性插值
    """

    # 关节空间方法（线性插值）
    corner_indices = [0, 1, 2, 3, 0]
    joint_angles_at_corners = []
    q_prev = np.zeros(6)
    for pose in square_poses:
        q = robot.inverse_kinematics(pose, q0=q_prev)
        joint_angles_at_corners.append(q)
        q_prev = q

    js_segments = []
    for i in range(len(corner_indices) - 1):
        qs = joint_angles_at_corners[corner_indices[i]]
        qe = joint_angles_at_corners[corner_indices[i + 1]]
        t = np.linspace(0, 1, points_per_edge)
        q_seg = np.zeros((points_per_edge, 6))
        for j in range(6):
            q_seg[:, j] = np.linspace(qs[j], qe[j], points_per_edge)
        if i > 0:
            js_segments.append(q_seg[1:])
        else:
            js_segments.append(q_seg)

    js_traj = np.vstack(js_segments)
    js_xyz = compute_endeffector_path(robot, js_traj)

    # 对比图
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(square_xyz[:, 0], square_xyz[:, 1], square_xyz[:, 2],
            'b-', linewidth=2, label='Cartesian space (straight line)')
    ax.plot(js_xyz[:, 0], js_xyz[:, 1], js_xyz[:, 2],
            'r--', linewidth=2, label='Joint space (non-straight)')
    ax.scatter(square_vertices_xyz[:, 0], square_vertices_xyz[:, 1], square_vertices_xyz[:, 2],
               color='k', s=80, marker='o', label='Vertices')

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('Cartesian Space vs Joint Space Interpolation')
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.show()

    # ==========================================
    # 实验 7: 圆弧 + 直线组合轨迹
    # ==========================================
    print("\n" + "-" * 60)
    print("实验 7: 组合轨迹（直线 + 圆弧）")
    print("-" * 60)

    # 跑道形轨迹：直线 → 圆弧 → 直线 → 圆弧
    z_comb = z_h

    # 四条边：下直线、右圆弧、上直线、左圆弧
    num_pts_line = 40
    num_pts_arc = 40

    # 下直线: (0.08, 0.10) → (0.24, 0.10)
    line1 = cartesian_linear_interpolation([0.08, 0.10, z_comb], [0.24, 0.10, z_comb], num_pts_line)

    # 右圆弧: (0.24, 0.10) → (0.24, 0.22), 圆心 (0.24, 0.16)
    arc1 = cartesian_arc_interpolation([0.24, 0.10, z_comb], [0.24, 0.22, z_comb],
                                       [0.24, 0.16, z_comb], num_pts_arc)

    # 上直线: (0.24, 0.22) → (0.08, 0.22)
    line2 = cartesian_linear_interpolation([0.24, 0.22, z_comb], [0.08, 0.22, z_comb], num_pts_line)

    # 左圆弧: (0.08, 0.22) → (0.08, 0.10), 圆心 (0.08, 0.16)
    arc2 = cartesian_arc_interpolation([0.08, 0.22, z_comb], [0.08, 0.10, z_comb],
                                       [0.08, 0.16, z_comb], num_pts_arc)

    combined_traj = np.vstack([line1, arc1[1:], line2[1:], arc2[1:]])

    plot_cartesian_trajectory(combined_traj,
                              title="Combined Trajectory (Line + Arc + Line + Arc)")

    print("\n实验完成！")
    print("=" * 60)
    print("讨论要点:")
    print("1. 笛卡尔空间直线插值：末端路径为直线，适合需要精确直线运动的场景")
    print("2. 三点圆弧插值：通用 3D 圆弧，可用于任意平面内的圆弧轨迹")
    print("3. 带抛物线过渡的直线插值：加减速平滑，适合实际物理系统")
    print("4. 关节空间 vs 笛卡尔空间的对比图清晰显示路径差异")
    print("5. 组合轨迹展示了直线+圆弧的复杂路径规划能力")
    print("=" * 60)
