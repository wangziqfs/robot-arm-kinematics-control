import roboticstoolbox as rtb
import numpy as np
import matplotlib.pyplot as plt
from spatialmath import SE3
import mujoco
import mujoco.viewer
import time


# ==========================================
# 通用基础类与辅助函数
# ==========================================
class RobotArmRTB:
    def __init__(self):
        self.L1 = rtb.DHLink(a=0, alpha=np.pi / 2, d=0.10, theta=0, qlim=[-np.pi / 2, np.pi / 2], offset=np.pi)
        self.L2 = rtb.DHLink(a=0.150, alpha=np.pi, d=0, theta=0, offset=np.pi / 2)
        self.L3 = rtb.DHLink(a=0.150, alpha=np.pi, d=0, theta=0)
        self.L4 = rtb.DHLink(a=0, alpha=-np.pi / 2, d=0.058, theta=0, offset=-np.pi / 2)
        self.L5 = rtb.DHLink(a=0, alpha=-np.pi / 2, d=0.080, theta=0)
        self.L6 = rtb.DHLink(a=0, alpha=0, d=0.042, theta=0, offset=-np.pi)
        self.arm = rtb.DHRobot([self.L1, self.L2, self.L3, self.L4, self.L5, self.L6], name='RobotArm')

    def forward_kinematics(self, joint_angles):
        return self.arm.fkine(joint_angles)

    def inverse_kinematics(self, T):
        q_ik = self.arm.ikine_LM(SE3(T), q0=np.zeros(6))
        return q_ik.q if q_ik.success else None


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


def calculate_velocity_acceleration(trajectory, dt=1):
    velocity = np.diff(trajectory, axis=0) / dt
    acceleration = np.diff(velocity, axis=0) / dt
    velocity = np.vstack([velocity[0:1, :], velocity])
    acceleration = np.vstack([acceleration[0:1, :], acceleration, acceleration[-1:, :]])
    return velocity, acceleration


def joint_plot(trajectory, velocity, acceleration, num_points=6):
    time_seq = np.linspace(0, 1, len(trajectory))
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))

    axes[0].set_title("Joint Position vs Time", fontsize=16)
    axes[0].set_ylabel('Position (rad)', fontsize=12)
    axes[1].set_title("Joint Velocity vs Time", fontsize=16)
    axes[1].set_ylabel('Velocity (rad/s)', fontsize=12)
    axes[2].set_title("Joint Acceleration vs Time", fontsize=16)
    axes[2].set_xlabel('Time', fontsize=12)
    axes[2].set_ylabel('Acceleration (rad/s^2)', fontsize=12)

    for i in range(num_points):
        axes[0].plot(time_seq, trajectory[:, i], label=f'Joint {i + 1}')
        axes[1].plot(time_seq, velocity[:, i], label=f'Joint {i + 1}')
        axes[2].plot(time_seq, acceleration[:, i], label=f'Joint {i + 1}')

    for ax in axes:
        ax.legend(loc='upper right')
        ax.grid(True)
    plt.tight_layout()
    plt.show()


# ==========================================
# 关节空间插值算法
# ==========================================
def linear_joint_interpolation(start_angles, end_angles, num_points):
    start_angles, end_angles = np.array(start_angles), np.array(end_angles)
    step_sizes = (end_angles - start_angles) / (num_points - 1)
    trajectory = np.zeros((num_points, len(start_angles)))
    for i in range(len(start_angles)):
        trajectory[:, i] = start_angles[i] + step_sizes[i] * np.arange(num_points)
    return trajectory


def cubic_joint_interpolation(start_angles, end_angles, num_points):
    t = np.linspace(0, 1, num_points)
    trajectory = np.zeros((num_points, len(start_angles)))
    for i in range(len(start_angles)):
        y0, y1 = start_angles[i], end_angles[i]
        a0, a1, a2, a3 = y0, 0, 3 * (y1 - y0), 2 * (y0 - y1)
        trajectory[:, i] = a3 * t ** 3 + a2 * t ** 2 + a1 * t + a0
    return trajectory


def quintic_joint_interpolation(start_angles, end_angles, num_points):
    start_angles, end_angles = np.array(start_angles), np.array(end_angles)
    q_trajectory, qd_trajectory, qdd_trajectory = (np.zeros((num_points, len(start_angles))) for _ in range(3))
    t = np.linspace(0, 1, num_points)

    for i in range(len(start_angles)):
        delta_q = end_angles[i] - start_angles[i]
        for j, ti in enumerate(t):
            q_trajectory[j, i] = start_angles[i] + delta_q * (6 * ti ** 5 - 15 * ti ** 4 + 10 * ti ** 3)
            qd_trajectory[j, i] = delta_q * (30 * ti ** 4 - 60 * ti ** 3 + 30 * ti ** 2)
            qdd_trajectory[j, i] = delta_q * (120 * ti ** 3 - 180 * ti ** 2 + 60 * ti)
    return q_trajectory, qd_trajectory, qdd_trajectory


def trapezoidal_joint_trajectory(q_start, q_end, num_points, accel_points=10, decel_points=10):
    q_start, q_end = np.array(q_start), np.array(q_end)
    delta_q = q_end - q_start
    t_cruise = num_points - accel_points - decel_points
    if t_cruise < 0: raise ValueError("轨迹点数不足以支持给定的加速和减速点数")

    q_trajectory, qd_trajectory, qdd_trajectory = (np.zeros((num_points, 6)) for _ in range(3))

    for i in range(6):
        if delta_q[i] == 0:
            q_trajectory[:, i] = q_start[i]
            continue

        denominator = accel_points * (0.5 * accel_points + t_cruise + 0.5 * decel_points)
        a_i = delta_q[i] / denominator if denominator != 0 else 0
        v_max_i = a_i * accel_points
        a_dec_i = v_max_i / decel_points if decel_points != 0 else 0

        for t in range(num_points):
            if t < accel_points:
                time = t + 1
                q_trajectory[t, i] = q_start[i] + 0.5 * a_i * time ** 2
                qd_trajectory[t, i], qdd_trajectory[t, i] = a_i * time, a_i
            elif t < accel_points + t_cruise:
                cruise_time = t - accel_points + 1
                q_trajectory[t, i] = q_start[i] + 0.5 * a_i * accel_points ** 2 + v_max_i * cruise_time
                qd_trajectory[t, i], qdd_trajectory[t, i] = v_max_i, 0
            else:
                t_rel = t - (accel_points + t_cruise)
                time_units = t_rel + 1
                q_prev = q_start[i] + 0.5 * a_i * accel_points ** 2 + v_max_i * t_cruise
                q_trajectory[t, i] = q_prev + v_max_i * time_units - 0.5 * a_dec_i * time_units ** 2
                qd_trajectory[t, i], qdd_trajectory[t, i] = v_max_i - a_dec_i * time_units, -a_dec_i

        q_trajectory[-1, i], qd_trajectory[-1, i] = q_end[i], 0.0
        qdd_trajectory[-1, i] = -a_dec_i if decel_points > 0 else 0

    return q_trajectory, qd_trajectory, qdd_trajectory


# ==========================================
# 主程序：关节空间实验
# ==========================================
if __name__ == '__main__':
    robot_mj = MujocoArmSim()
    num_points = 50

    # 1. 设置起始和目标关节角度
    q_start = np.array([0, 0, 0, 0, 0, 0])
    q_end = np.array([0, np.pi / 2, 0, np.pi / 4, 0, 0])

    # 2. 生成五次多项式插值轨迹
    print("正在生成五次多项式关节轨迹...")
    q_traj, qd_traj, qdd_traj = quintic_joint_interpolation(q_start, q_end, num_points)

    # 3. 绘制轨迹分析图
    joint_plot(q_traj, qd_traj, qdd_traj)

    # 4. MuJoCo 物理仿真
    if robot_mj.available:
        print("启动 MuJoCo 仿真...")
        with mujoco.viewer.launch_passive(robot_mj.model, robot_mj.data) as viewer:
            viewer.sync()
            start_time = time.time()
            while viewer.is_running():
                for i in range(len(q_traj)):
                    robot_mj.data.qpos = q_traj[i]
                    mujoco.mj_step(robot_mj.model, robot_mj.data)
                    viewer.sync()

                    while time.time() - start_time < 0.05:
                        pass
                    start_time = time.time()