import os
import numpy as np
import roboticstoolbox as rtb
import mujoco
import mujoco.viewer
import time
from typing import Optional, List, Tuple
from spatialmath import SE3


class RobotArmRTB:
    """基于 Robotics Toolbox 的机械臂运动学模型"""

    def __init__(self) -> None:
        """
        定义机械臂的各个关节（标准/改进 DH参数）
        DH表： [theta, d, a, alpha]
        """
        self.L1 = rtb.DHLink(a=0, alpha=np.pi / 2, d=0.10, theta=0, qlim=[-np.pi / 2, np.pi / 2], offset=np.pi)
        self.L2 = rtb.DHLink(a=0.150, alpha=np.pi, d=0, theta=0, offset=np.pi / 2)
        self.L3 = rtb.DHLink(a=0.150, alpha=np.pi, d=0, theta=0)
        self.L4 = rtb.DHLink(a=0, alpha=-np.pi / 2, d=0.058, theta=0, offset=-np.pi / 2)
        self.L5 = rtb.DHLink(a=0, alpha=-np.pi / 2, d=0.080, theta=0)
        self.L6 = rtb.DHLink(a=0, alpha=0, d=0.042, theta=0)

        self.arm = rtb.DHRobot([self.L1, self.L2, self.L3, self.L4, self.L5, self.L6], name='RobotArm')

    def forward_kinematics(self, joint_angles: np.ndarray) -> SE3:
        """
        计算机械臂的正运动学
        :param joint_angles: 各关节的角度（6维向量）
        :return: 末端执行器的位姿 (SE3对象)
        """
        return self.arm.fkine(joint_angles)

    def inverse_kinematics(self, target_pose: np.ndarray, q0: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """
        使用逆运动学求解关节角度
        :param target_pose: 目标位姿（4x4齐次变换矩阵）
        :param q0: 初始关节猜测值，有助于加快收敛或避免奇异点
        :return: 对应的关节角度，如果无解则返回 None
        """
        T = SE3(target_pose)
        if q0 is None:
            q0 = np.zeros(6)

        # 使用 Levenberg-Marquardt 法求解逆运动学
        q_ik = self.arm.ikine_LM(T, q0=q0)

        return q_ik.q if q_ik.success else None


class MujocoArmSim:
    """基于 Mujoco 的机械臂仿真模型"""

    def __init__(self, model_path: str = './mujoco_xml/scene_pos.xml') -> None:
        self.model = mujoco.MjModel.from_xml_path(self._mujoco_path(model_path))
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = 0.002

    @staticmethod
    def _mujoco_path(model_path: str) -> str | bytes:
        return model_path.encode('mbcs') if os.name == 'nt' else model_path

    def get_body_pose(self, body_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """获取指定 body 的位姿 (位置, 四元数, 旋转矩阵)"""
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id == -1:
            raise ValueError(f"Body '{body_name}' 不存在在 Mujoco 模型中")

        position = np.copy(self.data.body(body_id).xpos)
        quaternion = np.copy(self.data.body(body_id).xquat)
        rotation_matrix = np.copy(self.data.body(body_id).xmat).reshape(3, 3)

        return position, quaternion, rotation_matrix


class AdvancedRobotArmRTB(RobotArmRTB):
    """包含微分运动学的机械臂模型"""

    def jacobian(self, joint_angles: np.ndarray) -> np.ndarray:
        """计算机械臂在世界坐标系下的雅可比矩阵"""
        return self.arm.jacob0(joint_angles)

    def end_effector_velocity(self, joint_angles: np.ndarray, joint_velocities: np.ndarray) -> np.ndarray:
        """通过雅可比矩阵计算末端执行器速度 (v, w)"""
        J = self.jacobian(joint_angles)
        return J @ joint_velocities


class AdvancedMujocoArmSim(MujocoArmSim):
    """包含速度查询和重置功能的 Mujoco 仿真模型"""

    def get_body_velocity(self, body_name: str) -> Tuple[np.ndarray, np.ndarray]:
        """获取 body 在世界坐标系下的线速度和角速度"""
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id == -1:
            raise ValueError(f"Body '{body_name}' 不存在")

        body_state = self.data.body(body_id)
        rotation_matrix = body_state.xmat.reshape(3, 3)
        # cvel 包含相对于质心的速度，通过旋转矩阵转到全局坐标系
        global_linear_velocity = rotation_matrix @ body_state.cvel[0:3]
        global_angular_velocity = rotation_matrix @ body_state.cvel[3:]

        return global_linear_velocity, global_angular_velocity

    def reset(self) -> None:
        """重置仿真器状态"""
        mujoco.mj_resetData(self.model, self.data)


def experiment_trajectory_tracking(robot_rtb: AdvancedRobotArmRTB, robot_mj: AdvancedMujocoArmSim):
    """进行轨迹规划（画矩形）与 Mujoco 仿真验证实验"""
    print("\n[实验 3] 连续轨迹跟踪仿真 (画矩形)")

    # 1. 定义矩形的四个角点
    base_pose = np.eye(4)
    base_pose[:3, 3] = [0.2, 0.2, 0.2]
    offset = 0.05

    points = [base_pose.copy() for _ in range(4)]
    points[1][0, 3] += offset  # 点2: x方向偏移
    points[2][0, 3] += offset;
    points[2][2, 3] += offset  # 点3: x, z方向偏移
    points[3][2, 3] += offset  # 点4: z方向偏移

    # 2. 求解各点的逆运动学
    rectangle_solutions = []
    print("-> 正在计算矩形轨迹的逆运动学解...")
    for i, pt in enumerate(points):
        sol = robot_rtb.inverse_kinematics(pt)
        if sol is None:
            print(f"点 {i + 1} 求解失败！请检查工作空间。")
            return
        rectangle_solutions.append(sol)

    rectangle_solutions = np.array(rectangle_solutions)

    # 3. 在 Mujoco 中进行被动渲染仿真
    print("-> 启动 Mujoco 仿真器...")
    robot_mj.reset()
    site_id = mujoco.mj_name2id(robot_mj.model, mujoco.mjtObj.mjOBJ_SITE, "marker")

    try:
        with mujoco.viewer.launch_passive(robot_mj.model, robot_mj.data) as viewer:
            start_time = time.time()
            # 持续运行并循环播放轨迹
            while viewer.is_running():
                for index, solution in enumerate(rectangle_solutions):
                    # 更新标记点位置
                    if site_id != -1:
                        robot_mj.model.site_pos[site_id] = points[index][:3, 3]

                    # 驱动机械臂
                    robot_mj.data.qpos = solution
                    mujoco.mj_step(robot_mj.model, robot_mj.data)
                    viewer.sync()

                    # 简单延时控制点到点的时间
                    while time.time() - start_time < 1.0:
                        pass
                    start_time = time.time()
    except Exception as e:
        print(f"Mujoco 仿真过程中止或发生异常: {e}")


def experiment_differential_kinematics(robot_rtb: AdvancedRobotArmRTB, robot_mj: AdvancedMujocoArmSim):
    """微分运动学与雅可比矩阵验证"""
    print("\n[实验 4] 微分运动学分析 (Jacobian)")
    joint_angles = np.array([np.pi / 4, -np.pi / 4, np.pi / 6, -np.pi / 3, np.pi / 4, -np.pi / 6])
    joint_velocities = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    end_effector_name = "link6"

    # 1. RTB 计算雅可比及末端速度
    J_rtb = robot_rtb.jacobian(joint_angles)
    eff_vel_rtb = robot_rtb.end_effector_velocity(joint_angles, joint_velocities)
    print(f"-> RTB 计算雅可比矩阵:\n{np.round(J_rtb, 4)}")
    print(f"-> RTB 末端线速度: {eff_vel_rtb[:3]}")
    print(f"-> RTB 末端角速度: {eff_vel_rtb[3:]}")

    # 2. Mujoco 计算验证
    robot_mj.data.qpos = joint_angles
    robot_mj.data.qvel = joint_velocities
    mujoco.mj_forward(robot_mj.model, robot_mj.data)

    jac_pos = np.zeros((3, robot_mj.model.nv))
    jac_rot = np.zeros((3, robot_mj.model.nv))
    mujoco.mj_jacBody(robot_mj.model, robot_mj.data, jac_pos, jac_rot, robot_mj.model.body(end_effector_name).id)

    J_mj = np.vstack([jac_pos, jac_rot])
    print(f"-> Mujoco 内部雅可比矩阵:\n{np.round(J_mj, 4)}")


def run_level2_experiment():
    print("=== Level 2: 轨迹规划与微分运动学实验 ===")
    robot_rtb = AdvancedRobotArmRTB()
    robot_mj = AdvancedMujocoArmSim()

    # 执行微分运动学实验
    experiment_differential_kinematics(robot_rtb, robot_mj)

    # 执行轨迹跟踪实验（包含可视化）
    experiment_trajectory_tracking(robot_rtb, robot_mj)


if __name__ == "__main__":
    run_level2_experiment()