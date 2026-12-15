import numpy as np
import mujoco
import mujoco.viewer
import time
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False


def quat_to_mat(quat):
    """将四元数转换为旋转矩阵，quat = [w, x, y, z]"""
    w, x, y, z = quat
    return np.array([
        [1 - 2 * y**2 - 2 * z**2, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x**2 - 2 * z**2, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x**2 - 2 * y**2]
    ])

def rot_mat_to_error(R_desired, R_current):
    """从旋转矩阵差计算旋转误差向量（轴角表示）"""
    delta_R = R_desired @ R_current.T
    trace_val = np.trace(delta_R)
    theta = np.arccos(np.clip((trace_val - 1) / 2, -1.0, 1.0))

    if abs(theta) < 1e-6:
        return np.zeros(3)
    n = (1 / (2 * np.sin(theta))) * np.array([
        delta_R[2, 1] - delta_R[1, 2],
        delta_R[0, 2] - delta_R[2, 0],
        delta_R[1, 0] - delta_R[0, 1]
    ])
    return theta * n


class ImpedanceController:
    def __init__(self, dof, M_d=None, B_d=None, K_d=None):
        """
        初始化阻抗控制器（笛卡尔空间）
        :param dof: 机械臂自由度数
        :param M_d: 期望惯性矩阵 (6x6)
        :param B_d: 期望阻尼矩阵 (6x6)
        :param K_d: 期望刚度矩阵 (6x6)

        控制律（笛卡尔空间）:
          F_imp = M_d @ (xdd_des - xdd) + B_d @ (xd_des - xd) + K_d @ (x_des - x)
          tau = J^T @ F_imp + bias  (映射到关节空间 + 动力学补偿)
        """
        self.dof = dof
        self.M_d = np.eye(6) if M_d is None else M_d
        self.B_d = np.diag([20.0, 20.0, 20.0, 5.0, 5.0, 5.0]) if B_d is None else B_d
        self.K_d = np.diag([2000.0, 2000.0, 2000.0, 500.0, 500.0, 500.0]) if K_d is None else K_d

        self.tau_max = 50
        self.lambda_damping = 1e-6  # 阻尼伪逆系数

        # 目标状态
        self.desired_ee_pos = None   # [x, y, z, qw, qx, qy, qz]
        self.desired_ee_vel = np.zeros(6)
        self.desired_ee_acc = np.zeros(6)

        self.prev_ee_vel = np.zeros(6)
        self.dt = None

    def set_target(self, ee_pos=None, ee_vel=None, ee_acc=None, dt=None):
        """设置目标末端位姿、速度和加速度"""
        if ee_pos is not None:
            self.desired_ee_pos = np.array(ee_pos)
        if ee_vel is not None:
            self.desired_ee_vel = np.array(ee_vel)
        if ee_acc is not None:
            self.desired_ee_acc = np.array(ee_acc)
        if dt is not None:
            self.dt = dt

    def compute_torque(self, qdot, J, ee_pos, ee_quat, qfrc_bias, M):
        """
        计算阻抗控制力矩

        参数:
          qdot: 当前关节速度 (n,)
          J: 雅可比矩阵 (6xn)
          ee_pos: 当前末端位置 (3,)
          ee_quat: 当前末端四元数 (4,)
          qfrc_bias: 偏置力 C(q,qd) + G(q) (n,)
          M: 质量矩阵 (n,n)

        返回:
          tau: 关节力矩 (n,)
        """
        ee_vel = J @ qdot

        # 位置+姿态误差
        x_error = np.zeros(6)
        if self.desired_ee_pos is not None:
            pos_error = self.desired_ee_pos[:3] - ee_pos
            desired_quat = self.desired_ee_pos[3:]
            desired_rot = quat_to_mat(desired_quat)
            ee_rot = quat_to_mat(ee_quat)
            rot_error = rot_mat_to_error(desired_rot, ee_rot)
            x_error[:3] = pos_error
            x_error[3:] = rot_error

        # 末端加速度（数值微分，带低通滤波效果）
        alpha = 0.3  # 滤波系数
        if self.prev_ee_vel is not None and self.dt is not None and self.dt > 0:
            a_raw = (ee_vel - self.prev_ee_vel) / self.dt
            if not hasattr(self, '_filtered_acc'):
                self._filtered_acc = a_raw.copy()
            self._filtered_acc = alpha * a_raw + (1 - alpha) * self._filtered_acc
            a = self._filtered_acc
        else:
            a = np.zeros(6)
        self.prev_ee_vel = ee_vel.copy()

        # 阻抗控制力（笛卡尔空间）
        F_imp = (self.M_d @ (self.desired_ee_acc - a) +
                 self.B_d @ (self.desired_ee_vel - ee_vel) +
                 self.K_d @ x_error)

        # 阻尼伪逆，处理奇异性
        J_pinv = J.T @ np.linalg.inv(J @ J.T + self.lambda_damping * np.eye(6))

        # 惯性前馈
        q_ddot_des = J_pinv @ self.desired_ee_acc
        tau_inertia = M @ q_ddot_des

        # 映射到关节空间
        tau_imp = J.T @ F_imp
        tau = tau_imp + qfrc_bias + tau_inertia
        tau = np.clip(tau, -self.tau_max, self.tau_max)

        return tau


class MujocoArmSim:
    def __init__(self, model_path='./mujoco_xml/scene_torque.xml', M_d=None, B_d=None, K_d=None):
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = 0.001

        self.impedance_controller = ImpedanceController(
            dof=self.model.nv,
            M_d=M_d if M_d is not None else np.zeros((6, 6)),
            B_d=B_d if B_d is not None else np.diag([10.0, 10.0, 10.0, 10.0, 10.0, 10.0]),
            K_d=K_d if K_d is not None else np.diag([2000.0, 2000.0, 2000.0, 500.0, 500.0, 500.0])
        )
        self.ee_body_id = 6

    def set_target_ee_pos(self, target_ee_pos):
        """设置目标末端位姿，并传递时间步长"""
        self.impedance_controller.set_target(ee_pos=target_ee_pos, dt=self.model.opt.timestep)

    def get_ee_pose(self):
        """获取当前末端位姿"""
        ee_pos = self.data.body(self.ee_body_id).xpos
        ee_quat = self.data.body(self.ee_body_id).xquat
        return ee_pos.copy(), ee_quat.copy()

    def compute_J(self):
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacBody(self.model, self.data, jacp, jacr, self.ee_body_id)
        return np.vstack((jacp, jacr))

    def step_impedance(self):
        """执行一步阻抗控制仿真"""
        qdot = self.data.qvel
        ee_pos, ee_quat = self.get_ee_pose()
        J = self.compute_J()

        M = np.zeros((self.model.nv, self.model.nv))
        mujoco.mj_fullM(self.model, M, self.data.qM)
        mujoco.mj_rne(self.model, self.data, 0, self.data.qfrc_bias)

        tau = self.impedance_controller.compute_torque(
            qdot, J, ee_pos, ee_quat, self.data.qfrc_bias, M
        )
        self.data.ctrl[:6] = tau[:6]
        mujoco.mj_step(self.model, self.data)

    def run_batch(self, duration=5.0):
        """
        无GUI批量运行仿真，记录全部数据
        返回: {time, qpos, qvel, torque, ee_pos, ee_quat}
        """
        steps = int(duration / self.model.opt.timestep)
        data = {
            'time': np.zeros(steps),
            'qpos': np.zeros((steps, self.model.nq)),
            'qvel': np.zeros((steps, self.model.nv)),
            'torque': np.zeros((steps, 6)),
            'ee_pos': np.zeros((steps, 3)),
            'ee_quat': np.zeros((steps, 4)),
        }
        for i in range(steps):
            self.step_impedance()
            data['time'][i] = self.data.time
            data['qpos'][i, :] = self.data.qpos.copy()
            data['qvel'][i, :] = self.data.qvel.copy()
            data['torque'][i, :] = self.data.ctrl[:6].copy()
            ee_pos, ee_quat = self.get_ee_pose()
            data['ee_pos'][i, :] = ee_pos
            data['ee_quat'][i, :] = ee_quat
        return data


# =============================================================
# 实验二：阻抗控制实验 — 批量参数对比
# =============================================================
def run_impedance_experiments():
    """运行多组阻抗参数实验并对比结果"""
    target_ee_pos = np.array([0.1, 0.1, 0.3, 0, 0, 0, 1])

    param_sets = [
        {
            "name": "低刚度 (K=500, B=5)",
            "K_d": np.diag([500.0, 500.0, 500.0, 100.0, 100.0, 100.0]),
            "B_d": np.diag([5.0, 5.0, 5.0, 2.0, 2.0, 2.0]),
        },
        {
            "name": "中刚度 (K=2000, B=10)",
            "K_d": np.diag([2000.0, 2000.0, 2000.0, 500.0, 500.0, 500.0]),
            "B_d": np.diag([10.0, 10.0, 10.0, 10.0, 10.0, 10.0]),
        },
        {
            "name": "高刚度 (K=5000, B=30)",
            "K_d": np.diag([5000.0, 5000.0, 5000.0, 1000.0, 1000.0, 1000.0]),
            "B_d": np.diag([30.0, 30.0, 30.0, 20.0, 20.0, 20.0]),
        },
    ]

    all_data = []
    for ps in param_sets:
        print(f"运行: {ps['name']}")
        arm = MujocoArmSim(M_d=np.zeros((6, 6)), B_d=ps["B_d"], K_d=ps["K_d"])
        arm.set_target_ee_pos(target_ee_pos)
        data = arm.run_batch(duration=5.0)
        all_data.append({"name": ps["name"], "data": data})
        print(f"  结束位置: {data['ee_pos'][-1]}")

    # -------- 图1：末端位置跟踪曲线对比 --------
    plt.figure(figsize=(14, 8))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    for idx, result in enumerate(all_data):
        d = result["data"]
        for axis_idx, axis_name in enumerate(['X', 'Y', 'Z']):
            plt.subplot(2, 3, axis_idx + 1)
            plt.plot(d['time'], d['ee_pos'][:, axis_idx],
                     color=colors[idx], label=result['name'], linewidth=1.5)
            plt.axhline(y=target_ee_pos[axis_idx], color='gray', ls='--', alpha=0.5)
            plt.xlabel('Time (s)')
            plt.ylabel(f'{axis_name} (m)')
            plt.title(f'末端 {axis_name} 方向位置')
            plt.legend(fontsize=7)
            plt.grid(True)

    # 位置误差
    for idx, result in enumerate(all_data):
        d = result["data"]
        pos_err = np.linalg.norm(d['ee_pos'] - target_ee_pos[:3], axis=1)
        plt.subplot(2, 3, 5)
        plt.plot(d['time'], pos_err, color=colors[idx], label=result['name'], linewidth=1.5)
        plt.xlabel('Time (s)')
        plt.ylabel('Position Error (m)')
        plt.title('末端位置误差范数')
        plt.legend(fontsize=7)
        plt.grid(True)

    # 控制力矩
    for idx, result in enumerate(all_data):
        d = result["data"]
        torque_norm = np.linalg.norm(d['torque'], axis=1)
        plt.subplot(2, 3, 6)
        plt.plot(d['time'], torque_norm, color=colors[idx], label=result['name'], linewidth=1.5)
        plt.xlabel('Time (s)')
        plt.ylabel('Torque Norm (Nm)')
        plt.title('控制力矩范数')
        plt.legend(fontsize=7)
        plt.grid(True)

    plt.suptitle('阻抗控制 — 不同刚度参数对比', fontsize=14)
    plt.tight_layout()
    plt.show()

    # -------- 图2：末端位置3D轨迹 --------
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    for idx, result in enumerate(all_data):
        d = result["data"]
        ax.plot(d['ee_pos'][:, 0], d['ee_pos'][:, 1], d['ee_pos'][:, 2],
                color=colors[idx], label=result['name'], linewidth=1.5)
    ax.scatter(*target_ee_pos[:3], color='red', marker='*', s=200, label='Target')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('阻抗控制 — 末端3D轨迹')
    ax.legend()
    plt.tight_layout()
    plt.show()

    print("\n阻抗控制批量实验完成！")

    return all_data


# =============================================================
# 主程序：交互式仿真 + 批量实验
# =============================================================
if __name__ == '__main__':
    import sys

    # 命令行参数控制：--batch 只运行批量实验（无GUI）
    if '--batch' in sys.argv:
        run_impedance_experiments()
        sys.exit(0)

    # ========== 交互式仿真（带MuJoCo Viewer） ==========
    print("="*60)
    print("阻抗控制交互式仿真")
    print("="*60)
    print("MuJoCo Viewer交互操作说明:")
    print("  · Ctrl + 右键拖拽 → 对选中物体施加外力")
    print("  · Ctrl + 左键拖拽 → 旋转视角")
    print("  · 滚轮 → 缩放")
    print("  · 双击选中末端连杆(body 6)，施加外力可观察阻抗柔顺特性")
    print("="*60)

    arm = MujocoArmSim()

    DURATION = 20
    FRAMERATE = 60

    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(arm.model, camera)
    camera.distance = 2

    # 记录数据
    time_points = []
    torque_data = []
    qpos_data = []
    end_poses = []

    target_ee_pos = np.array([0.1, 0.1, 0.3, 0, 0, 0, 1])
    arm.set_target_ee_pos(target_ee_pos)

    print("初始关节位置:", arm.data.qpos)
    init_pos, init_quat = arm.get_ee_pose()
    print("初始末端位置:", init_pos)
    print(f"目标末端位置: {target_ee_pos[:3]}")
    print("初始位置误差:", np.linalg.norm(init_pos - target_ee_pos[:3]))

    with mujoco.viewer.launch_passive(arm.model, arm.data) as viewer:
        start_time = time.time()
        while viewer.is_running() and (time.time() - start_time) < DURATION:
            arm.step_impedance()
            time_points.append(arm.data.time)
            torque_data.append(arm.data.ctrl.copy())
            ee_pos, ee_quat = arm.get_ee_pose()
            end_poses.append(ee_pos.copy())
            qpos_data.append(arm.data.qpos.copy())

            if len(time_points) % 100 == 0:
                pos_err = np.linalg.norm(ee_pos - target_ee_pos[:3])
                print(f"时间: {arm.data.time:.2f}s, 末端: ({ee_pos[0]:.3f}, {ee_pos[1]:.3f}, {ee_pos[2]:.3f}), 误差: {pos_err:.4f}m")

            viewer.sync()

    print("仿真结束")
    print(f"最终末端位置: ({ee_pos[0]:.4f}, {ee_pos[1]:.4f}, {ee_pos[2]:.4f})")
    print(f"最终位置误差: {np.linalg.norm(ee_pos - target_ee_pos[:3]):.4f}m")

    # -------- 交互式仿真结果绘图 --------
    time_array = np.array(time_points)
    torque_array = np.array(torque_data)
    qpos_array = np.array(qpos_data)
    end_pose_array = np.array(end_poses)

    # 关节力矩
    plt.figure(figsize=(12, 6))
    for i in range(6):
        plt.plot(time_array, torque_array[:, i], label=f'Joint {i + 1}')
    plt.xlabel('Time (s)')
    plt.ylabel('Torque (Nm)')
    plt.title('阻抗控制 — 关节力矩')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    # plt.savefig('ic_joint_torques.png', dpi=300)  # 改为弹窗显示

    # 关节位置
    plt.figure(figsize=(12, 6))
    for i in range(6):
        plt.plot(time_array, qpos_array[:, i], label=f'Joint {i + 1}')
    plt.xlabel('Time (s)')
    plt.ylabel('Joint Position (rad)')
    plt.title('阻抗控制 — 关节位置')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    # plt.savefig('ic_joint_pos.png', dpi=300)

    # 末端位置 + 目标
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 1, 1)
    plt.plot(time_array, end_pose_array[:, 0], label='X')
    plt.plot(time_array, end_pose_array[:, 1], label='Y')
    plt.plot(time_array, end_pose_array[:, 2], label='Z')
    plt.axhline(y=target_ee_pos[0], color='C0', ls='--', alpha=0.5)
    plt.axhline(y=target_ee_pos[1], color='C1', ls='--', alpha=0.5)
    plt.axhline(y=target_ee_pos[2], color='C2', ls='--', alpha=0.5)
    plt.xlabel('Time (s)')
    plt.ylabel('Position (m)')
    plt.title('阻抗控制 — 末端位置（虚线为目标位置）')
    plt.legend()
    plt.grid(True)

    # 位置误差
    pos_error_norm = np.linalg.norm(end_pose_array - target_ee_pos[:3], axis=1)
    plt.subplot(2, 1, 2)
    plt.plot(time_array, pos_error_norm, 'r-')
    plt.xlabel('Time (s)')
    plt.ylabel('Error (m)')
    plt.title('末端位置误差范数')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # 运行批量对比实验
    print("\n是否运行批量参数对比实验？(y/n)")
    if input().strip().lower() == 'y':
        run_impedance_experiments()
