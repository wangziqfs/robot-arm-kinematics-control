import os
import numpy as np
import roboticstoolbox as rtb
from spatialmath import SE3
import mujoco
from typing import Optional, List, Tuple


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


def run_level1_experiment():
    """Level 1 实验主函数：正运动学与单点逆运动学验证"""
    print("=== Level 1: 基础正逆运动学实验 ===")
    robot_rtb = RobotArmRTB()
    robot_mj = MujocoArmSim()
    end_effector_name = 'link6'

    # --- 实验 1: 正运动学 (Forward Kinematics) ---
    print("\n[实验 1] 正运动学验证")
    joint_angles = np.array([np.pi / 4, -np.pi / 4, np.pi / 6, -np.pi / 3, np.pi / 4, -np.pi / 6])

    # 1. RTB 计算
    T = robot_rtb.forward_kinematics(joint_angles)
    print(f"-> RTB 计算位置: {T.t}")
    print(f"-> RTB 计算旋转矩阵:\n{T.R}")

    # 2. Mujoco 仿真验证
    robot_mj.data.qpos = joint_angles
    mujoco.mj_kinematics(robot_mj.model, robot_mj.data)
    eff_pos, _, eff_rot = robot_mj.get_body_pose(end_effector_name)
    print(f"-> Mujoco 获取位置: {eff_pos}")
    print(f"-> Mujoco 获取旋转矩阵:\n{eff_rot}")

    # --- 实验 2: 单点逆运动学 (Inverse Kinematics) ---
    print("\n[实验 2] 单点逆运动学求解")
    target_pose = np.eye(4)
    target_pose[:3, 3] = [0.2, 0.2, 0.2]  # 设置目标位置 (x, y, z)

    ik_solution = robot_rtb.inverse_kinematics(target_pose)
    if ik_solution is not None:
        print(f"-> IK 求解成功, 关节角度解: {np.round(ik_solution, 4)}")
        # 验证解的正确性
        verify_T = robot_rtb.forward_kinematics(ik_solution)
        print(f"-> 代入正运动学验证位置误差: {np.linalg.norm(target_pose[:3, 3] - verify_T.t):.6f}")
    else:
        print("-> IK 求解失败，可能超出工作空间或陷入奇异点。")

    # 启动交互式示教界面
    print("\n启动 RTB 交互式示教界面...")
    robot_rtb.arm.teach(joint_angles)


if __name__ == "__main__":
    run_level1_experiment()