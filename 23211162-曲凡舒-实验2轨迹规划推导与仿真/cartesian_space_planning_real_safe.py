import roboticstoolbox as rtb
import numpy as np
import matplotlib.pyplot as plt
from spatialmath import SE3, SO3
import mujoco
import mujoco.viewer
import time


# ==========================================
# 实物关节限位设置
# ==========================================
# 注意：这里的限位单位是 degree，程序内部会统一转换为 rad。
JOINT_UPPER_DEG = np.array([85, 90, 149, 142, 150, 180], dtype=float)
JOINT_LOWER_DEG = np.array([-85, -90, -149, -142, -180, -180], dtype=float)

JOINT_UPPER_RAD = np.deg2rad(JOINT_UPPER_DEG)
JOINT_LOWER_RAD = np.deg2rad(JOINT_LOWER_DEG)

# 实物实验建议预留安全裕度，不建议贴着机械限位运行。
SAFETY_MARGIN_DEG = 3.0


# ==========================================
# 通用基础类与辅助函数
# ==========================================
class RobotArmRTB:
    def __init__(self):
        self.joint_lower_deg = JOINT_LOWER_DEG.copy()
        self.joint_upper_deg = JOINT_UPPER_DEG.copy()
        self.joint_lower_rad = JOINT_LOWER_RAD.copy()
        self.joint_upper_rad = JOINT_UPPER_RAD.copy()

        self.L1 = rtb.DHLink(
            a=0,
            alpha=np.pi / 2,
            d=0.10,
            theta=0,
            qlim=[self.joint_lower_rad[0], self.joint_upper_rad[0]],
            offset=np.pi
        )

        self.L2 = rtb.DHLink(
            a=0.150,
            alpha=np.pi,
            d=0,
            theta=0,
            qlim=[self.joint_lower_rad[1], self.joint_upper_rad[1]],
            offset=np.pi / 2
        )

        self.L3 = rtb.DHLink(
            a=0.150,
            alpha=np.pi,
            d=0,
            theta=0,
            qlim=[self.joint_lower_rad[2], self.joint_upper_rad[2]]
        )

        self.L4 = rtb.DHLink(
            a=0,
            alpha=-np.pi / 2,
            d=0.058,
            theta=0,
            qlim=[self.joint_lower_rad[3], self.joint_upper_rad[3]],
            offset=-np.pi / 2
        )

        self.L5 = rtb.DHLink(
            a=0,
            alpha=-np.pi / 2,
            d=0.080,
            theta=0,
            qlim=[self.joint_lower_rad[4], self.joint_upper_rad[4]]
        )

        self.L6 = rtb.DHLink(
            a=0,
            alpha=0,
            d=0.042,
            theta=0,
            qlim=[self.joint_lower_rad[5], self.joint_upper_rad[5]],
            offset=-np.pi
        )

        self.arm = rtb.DHRobot(
            [self.L1, self.L2, self.L3, self.L4, self.L5, self.L6],
            name='RobotArm'
        )

    def inverse_kinematics(self, T, q0=None):
        """
        逆运动学求解。
        q0 使用上一时刻关节角作为初值，可以提高连续轨迹求解的稳定性。
        """
        if q0 is None:
            q0 = np.zeros(6)

        q_ik = self.arm.ikine_LM(SE3(T), q0=q0)

        if q_ik.success:
            return q_ik.q
        return None


class MujocoArmSim:
    def __init__(self, model_path='./mujoco_xml/scene_pos.xml'):
        try:
            self.model = mujoco.MjModel.from_xml_path(model_path)
            self.data = mujoco.MjData(self.model)
            self.model.opt.timestep = 0.002
            self.available = True
        except ValueError as e:
            print(f"MuJoCo 模型加载失败，跳过仿真环节: {e}")
            self.available = False
        except FileNotFoundError as e:
            print(f"MuJoCo 模型文件未找到，跳过仿真环节: {e}")
            self.available = False


def calculate_velocity_acceleration(trajectory, dt):
    """
    根据关节角轨迹差分计算速度和加速度。
    trajectory: 关节角轨迹，形状为 (num_points, 6)
    dt: 时间间隔
    """
    velocity = np.diff(trajectory, axis=0) / dt
    acceleration = np.diff(velocity, axis=0) / dt

    # 补齐点数，使位置、速度、加速度数组长度一致
    velocity = np.vstack([velocity[0:1, :], velocity])
    acceleration = np.vstack([
        acceleration[0:1, :],
        acceleration,
        acceleration[-1:, :]
    ])

    return velocity, acceleration


def joint_plot(trajectory, velocity, acceleration, num_joints=6):
    """
    绘制关节角、关节角速度、关节角加速度曲线。
    """
    time_seq = np.linspace(0, 1, len(trajectory))

    fig, axes = plt.subplots(3, 1, figsize=(12, 10))

    axes[0].set_title("Joint Position vs Time (Derived from IK)", fontsize=16)
    axes[0].set_ylabel('Position (rad)', fontsize=12)

    axes[1].set_title("Joint Velocity vs Time", fontsize=16)
    axes[1].set_ylabel('Velocity (rad/s)', fontsize=12)

    axes[2].set_title("Joint Acceleration vs Time", fontsize=16)
    axes[2].set_xlabel('Normalized Time', fontsize=12)
    axes[2].set_ylabel('Acceleration (rad/s^2)', fontsize=12)

    for i in range(num_joints):
        axes[0].plot(time_seq, trajectory[:, i], label=f'Joint {i + 1}')
        axes[1].plot(time_seq, velocity[:, i], label=f'Joint {i + 1}')
        axes[2].plot(time_seq, acceleration[:, i], label=f'Joint {i + 1}')

    for ax in axes:
        ax.legend(loc='upper right')
        ax.grid(True)

    plt.tight_layout()
    plt.show()


# ==========================================
# 实物限位检查函数
# ==========================================
def normalize_equivalent_joint_angles(q_rad, q_ref_rad, lower_rad, upper_rad, margin_deg=3.0):
    """
    将 IK 求得的关节角转换为尽可能靠近上一时刻 q_ref_rad 的等效角。
    例如 190° 与 -170° 在数学上等效，但实物限位通常只允许其中一种。
    这里不是裁剪，而是在 q + 2kπ 的等效角中选择限位内且最连续的一组。
    """
    q_rad = np.asarray(q_rad, dtype=float)
    q_ref_rad = np.asarray(q_ref_rad, dtype=float)

    margin_rad = np.deg2rad(margin_deg)
    safe_lower = lower_rad + margin_rad
    safe_upper = upper_rad - margin_rad

    q_norm = q_rad.copy()

    for j in range(len(q_rad)):
        candidates = np.array([q_rad[j] + 2 * np.pi * k for k in range(-2, 3)])
        valid_candidates = candidates[
            (candidates >= safe_lower[j]) & (candidates <= safe_upper[j])
        ]

        if len(valid_candidates) > 0:
            q_norm[j] = valid_candidates[np.argmin(np.abs(valid_candidates - q_ref_rad[j]))]
        else:
            # 如果没有等效角落在安全范围内，保留原解，后续由限位检查报错终止。
            q_norm[j] = q_rad[j]

    return q_norm


def check_joint_limits(q_rad, lower_rad, upper_rad, margin_deg=3.0):
    """
    检查单个轨迹点的关节角是否位于安全限位内。
    margin_deg 为安全裕度，实物验证建议至少留 3°。
    """
    margin_rad = np.deg2rad(margin_deg)

    safe_lower = lower_rad + margin_rad
    safe_upper = upper_rad - margin_rad

    return np.all(q_rad >= safe_lower) and np.all(q_rad <= safe_upper)


def report_single_joint_limit_error(idx, q_rad, lower_rad, upper_rad, margin_deg=3.0):
    """
    打印某个轨迹点的详细超限信息。
    """
    q_deg = np.rad2deg(q_rad)
    lower_safe_deg = np.rad2deg(lower_rad) + margin_deg
    upper_safe_deg = np.rad2deg(upper_rad) - margin_deg

    print("\n========== 轨迹点超限详情 ==========")
    print(f"超限轨迹点编号: {idx}")
    for j in range(6):
        status = "OK"
        if q_deg[j] < lower_safe_deg[j]:
            status = "LOWER_LIMIT_EXCEEDED"
        elif q_deg[j] > upper_safe_deg[j]:
            status = "UPPER_LIMIT_EXCEEDED"

        print(
            f"Joint {j + 1}: "
            f"q = {q_deg[j]:.3f} deg, "
            f"safe range = [{lower_safe_deg[j]:.3f}, {upper_safe_deg[j]:.3f}] deg, "
            f"{status}"
        )
    print("====================================\n")


def report_joint_range(joint_trajectories, lower_rad, upper_rad):
    """
    输出整条轨迹的关节角范围，并判断是否超过机械限位。
    注意：这里报告的是机械限位本身，不含安全裕度。
    """
    q_min_deg = np.rad2deg(np.min(joint_trajectories, axis=0))
    q_max_deg = np.rad2deg(np.max(joint_trajectories, axis=0))

    lower_deg = np.rad2deg(lower_rad)
    upper_deg = np.rad2deg(upper_rad)

    print("\n========== 关节限位检查结果 ==========")

    all_safe = True

    for i in range(6):
        print(
            f"Joint {i + 1}: "
            f"轨迹范围 [{q_min_deg[i]:.3f}, {q_max_deg[i]:.3f}] deg, "
            f"机械限位 [{lower_deg[i]:.3f}, {upper_deg[i]:.3f}] deg"
        )

        if q_min_deg[i] < lower_deg[i] or q_max_deg[i] > upper_deg[i]:
            print(f"  >>> 警告：Joint {i + 1} 超出机械关节限位！")
            all_safe = False

    if all_safe:
        print("结果：整条轨迹未超过给定机械限位。")
    else:
        print("结果：轨迹存在机械超限点，不能直接用于实物。")

    print("=====================================\n")

    return all_safe


def report_joint_safe_range(joint_trajectories, lower_rad, upper_rad, margin_deg=3.0):
    """
    输出整条轨迹是否位于带安全裕度的范围内。
    """
    q_min_deg = np.rad2deg(np.min(joint_trajectories, axis=0))
    q_max_deg = np.rad2deg(np.max(joint_trajectories, axis=0))

    safe_lower_deg = np.rad2deg(lower_rad) + margin_deg
    safe_upper_deg = np.rad2deg(upper_rad) - margin_deg

    print("\n========== 实物安全裕度检查结果 ==========")
    print(f"安全裕度: {margin_deg:.1f} deg")

    all_safe = True

    for i in range(6):
        print(
            f"Joint {i + 1}: "
            f"轨迹范围 [{q_min_deg[i]:.3f}, {q_max_deg[i]:.3f}] deg, "
            f"安全范围 [{safe_lower_deg[i]:.3f}, {safe_upper_deg[i]:.3f}] deg"
        )

        if q_min_deg[i] < safe_lower_deg[i] or q_max_deg[i] > safe_upper_deg[i]:
            print(f"  >>> 警告：Joint {i + 1} 超出安全裕度范围！")
            all_safe = False

    if all_safe:
        print("结果：整条轨迹满足安全裕度要求。")
    else:
        print("结果：轨迹不满足安全裕度要求，不建议上实物。")

    print("=========================================\n")

    return all_safe


def report_max_joint_step(joint_trajectories):
    """
    检查相邻轨迹点之间的最大关节角变化。
    这个值不是绝对安全标准，但可以辅助判断轨迹是否存在跳变。
    """
    joint_step_deg = np.rad2deg(np.diff(joint_trajectories, axis=0))
    max_abs_step_deg = np.max(np.abs(joint_step_deg), axis=0)

    print("\n========== 相邻轨迹点最大变化量 ==========")
    for i in range(6):
        print(f"Joint {i + 1}: max step = {max_abs_step_deg[i]:.3f} deg")
    print("=========================================\n")

    return max_abs_step_deg


# ==========================================
# 笛卡尔空间插值算法
# ==========================================
def cartesian_linear_interpolation(start_pos, end_pos, num_points):
    """
    笛卡尔空间位置直线插值。
    这里只对 xyz 位置进行线性插值，不处理姿态。
    """
    start_pos = np.array(start_pos)
    end_pos = np.array(end_pos)

    x_vals = np.linspace(start_pos[0], end_pos[0], num_points)
    y_vals = np.linspace(start_pos[1], end_pos[1], num_points)
    z_vals = np.linspace(start_pos[2], end_pos[2], num_points)

    return np.vstack([x_vals, y_vals, z_vals]).T


def cartesian_linear_interpolation_with_parabolic_transition(
        start_pos,
        end_pos,
        num_points,
        alpha=0.1
):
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
    平移部分采用线性插值，旋转部分采用 SO3 插值。
    """
    start_pose = SE3(start_pose)
    end_pose = SE3(end_pose)

    trajectory = []
    t = np.linspace(0, 1, num_points)

    start_trans = start_pose.t
    end_trans = end_pose.t

    start_rot = SO3(start_pose.R)
    end_rot = SO3(end_pose.R)

    for ti in t:
        # 位置线性插值
        trans = (1 - ti) * start_trans + ti * end_trans

        # 姿态插值
        rot = start_rot.interp(end_rot, ti)

        # 组合为 SE3 位姿
        pose = SE3(trans) * SE3(rot)
        trajectory.append(pose)

    return trajectory


def cartesian_arc_interpolation(start_pos, end_pos, center_pos, num_points):
    """
    笛卡尔空间圆弧插值。
    默认在 xy 平面内生成圆弧，z 坐标保持不变。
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


def generate_square_se3_trajectory(square_poses, points_per_edge):
    """
    生成末端正方形闭合轨迹。

    square_poses 应包含五个点：
    [P1, P2, P3, P4, P1]

    points_per_edge 表示每条边的插值点数。
    """
    full_trajectory = []

    for i in range(len(square_poses) - 1):
        segment = cartesian_se3_interpolation(
            square_poses[i],
            square_poses[i + 1],
            points_per_edge
        )

        # 从第二条边开始，去掉第一个点，避免顶点重复
        if i > 0:
            segment = segment[1:]

        full_trajectory.extend(segment)

    return full_trajectory


def save_joint_trajectory_csv(joint_trajectories, filename="joint_trajectory_for_real_robot_deg.csv"):
    """
    导出关节轨迹，单位为 degree。
    如果实物控制器使用 rad，请不要直接使用该 CSV。
    """
    joint_trajectories_deg = np.rad2deg(joint_trajectories)

    np.savetxt(
        filename,
        joint_trajectories_deg,
        delimiter=",",
        header="J1_deg,J2_deg,J3_deg,J4_deg,J5_deg,J6_deg",
        comments="",
        fmt="%.6f"
    )

    print(f"已导出关节轨迹 CSV：{filename}")
    print("注意：该 CSV 单位为 degree。上实物前必须确认控制器单位、关节顺序和零位方向。")


# ==========================================
# 主程序：笛卡尔空间正方形轨迹实验
# ==========================================
if __name__ == '__main__':
    robot = RobotArmRTB()
    robot_mj = MujocoArmSim()

    # 每条边的插值点数。
    # 实物验证时可以适当增大，比如 50~80，让轨迹更细。
    points_per_edge = 50

    # 正方形轨迹所在高度。
    z_height = 0.28

    # ==========================================
    # 1. 设置末端正方形轨迹的四个顶点
    # ==========================================
    # 第一次上实物建议正方形不要太大。
    # 当前设置边长约 0.06 m，相比 0.12 m 更稳妥。
    # 轨迹顺序：P1 -> P2 -> P3 -> P4 -> P1
    square_poses = [
        SE3(0.11, 0.11, z_height) * SE3.Rx(0),
        SE3(0.17, 0.11, z_height) * SE3.Rx(0),
        SE3(0.17, 0.17, z_height) * SE3.Rx(0),
        SE3(0.11, 0.17, z_height) * SE3.Rx(0),
        SE3(0.11, 0.11, z_height) * SE3.Rx(0)
    ]

    # ==========================================
    # 2. 生成正方形 SE3 轨迹
    # ==========================================
    print("正在生成末端正方形 SE3 轨迹...")

    se3_trajectory = generate_square_se3_trajectory(
        square_poses,
        points_per_edge
    )

    cartesian_xyz_traj = np.array([pose.t for pose in se3_trajectory])
    vertex_xyz = np.array([pose.t for pose in square_poses])

    # ==========================================
    # 3. 绘制末端执行器正方形轨迹
    # ==========================================
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(
        cartesian_xyz_traj[:, 0],
        cartesian_xyz_traj[:, 1],
        cartesian_xyz_traj[:, 2],
        label='Square SE3 Trajectory'
    )

    ax.scatter(
        vertex_xyz[:, 0],
        vertex_xyz[:, 1],
        vertex_xyz[:, 2],
        s=45,
        label='Square Vertices'
    )

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('End Effector Square Trajectory (Cartesian Space)')
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.show()

    # ==========================================
    # 4. 逆运动学求解 + 实物关节限位逐点检查
    # ==========================================
    print("正在进行逆运动学求解并检查实物关节限位...")

    joint_trajectories = []
    valid_xyz_bk = []

    # 使用上一时刻的关节角作为下一时刻 IK 初值。
    q_prev = np.zeros(6)

    # 先检查初始关节角是否在安全范围内。
    if not check_joint_limits(
        q_prev,
        robot.joint_lower_rad,
        robot.joint_upper_rad,
        margin_deg=SAFETY_MARGIN_DEG
    ):
        raise RuntimeError("初始关节角 q_prev = 0 不在安全限位内，请检查机械臂零位定义。")

    for idx, pose in enumerate(se3_trajectory):
        q = robot.inverse_kinematics(pose, q0=q_prev)

        if q is None:
            print(f"错误：第 {idx} 个轨迹点逆运动学无解。")
            raise RuntimeError("存在逆运动学无解点，终止程序。不能用于实物机械臂。")

        # 将 q 转换为尽可能靠近上一点且满足限位的等效角表示。
        q = normalize_equivalent_joint_angles(
            q,
            q_prev,
            robot.joint_lower_rad,
            robot.joint_upper_rad,
            margin_deg=SAFETY_MARGIN_DEG
        )

        # 逐点限位检查。超限直接终止，绝不裁剪。
        if not check_joint_limits(
            q,
            robot.joint_lower_rad,
            robot.joint_upper_rad,
            margin_deg=SAFETY_MARGIN_DEG
        ):
            report_single_joint_limit_error(
                idx,
                q,
                robot.joint_lower_rad,
                robot.joint_upper_rad,
                margin_deg=SAFETY_MARGIN_DEG
            )
            raise RuntimeError("存在关节超出安全限位的轨迹点，终止程序。不能用于实物机械臂。")

        joint_trajectories.append(q)
        q_prev = q
        valid_xyz_bk.append([pose.x, pose.y, pose.z])

    joint_trajectories = np.array(joint_trajectories)
    valid_xyz_bk = np.array(valid_xyz_bk)

    print(f"轨迹点总数: {len(joint_trajectories)}")

    # ==========================================
    # 5. 整条轨迹安全检查与导出
    # ==========================================
    mechanical_limit_ok = report_joint_range(
        joint_trajectories,
        robot.joint_lower_rad,
        robot.joint_upper_rad
    )

    safe_margin_ok = report_joint_safe_range(
        joint_trajectories,
        robot.joint_lower_rad,
        robot.joint_upper_rad,
        margin_deg=SAFETY_MARGIN_DEG
    )

    report_max_joint_step(joint_trajectories)

    if not mechanical_limit_ok:
        raise RuntimeError("轨迹超过机械关节限位，禁止用于实物。")

    if not safe_margin_ok:
        raise RuntimeError("轨迹未满足安全裕度要求，不建议用于实物。")

    # 导出给实物验证前检查用的关节角 CSV，单位 degree。
    save_joint_trajectory_csv(
        joint_trajectories,
        filename="joint_trajectory_for_real_robot_deg.csv"
    )

    # ==========================================
    # 6. 计算关节速度与加速度，并绘图
    # ==========================================
    dt = 1.0 / (len(joint_trajectories) - 1)

    se3_vel, se3_acc = calculate_velocity_acceleration(
        joint_trajectories,
        dt=dt
    )

    joint_plot(joint_trajectories, se3_vel, se3_acc)

    # ==========================================
    # 7. MuJoCo 物理仿真
    # ==========================================
    if robot_mj.available:
        print("启动 MuJoCo 仿真...")

        with mujoco.viewer.launch_passive(robot_mj.model, robot_mj.data) as viewer:
            viewer.sync()

            while viewer.is_running():
                # 清空用户自定义几何体
                viewer.user_scn.ngeom = 0

                # 在 MuJoCo 中绘制末端轨迹点
                max_geom_capacity = getattr(viewer.user_scn, "maxgeom", len(viewer.user_scn.geoms))
                max_geom = min(len(valid_xyz_bk), max_geom_capacity)

                for i in range(max_geom):
                    mujoco.mjv_initGeom(
                        viewer.user_scn.geoms[i],
                        type=mujoco.mjtGeom.mjGEOM_SPHERE,
                        size=[0.004, 0, 0],
                        pos=valid_xyz_bk[i],
                        mat=np.eye(3).flatten(),
                        rgba=np.array([1, 0, 0, 0.5])
                    )

                viewer.user_scn.ngeom = max_geom

                # 让机械臂按照正方形轨迹运动
                for i in range(len(joint_trajectories)):
                    if not viewer.is_running():
                        break

                    # 只给前 6 个关节赋值，避免 qpos 维度不一致
                    robot_mj.data.qpos[:6] = joint_trajectories[i]

                    mujoco.mj_step(robot_mj.model, robot_mj.data)
                    viewer.sync()

                    # 这里控制仿真播放速度。上实物时不要用这个作为控制周期依据。
                    time.sleep(0.05)
