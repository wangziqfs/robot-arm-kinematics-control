from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

try:
    import roboticstoolbox as rtb
    from spatialmath import SE3
except Exception as e:  # pragma: no cover
    raise ImportError(
        "未能导入 roboticstoolbox / spatialmath，请先在当前虚拟环境安装相关依赖。"
    ) from e

try:
    import mujoco
    import mujoco.viewer
except Exception as e:  # pragma: no cover
    raise ImportError("未能导入 mujoco，请先安装 Mujoco Python 包。") from e


class RobotArmRTB:
    """基于 Robotics Toolbox 的 6 自由度机械臂模型。"""

    def __init__(self) -> None:
        # 这里严格采用 level1 / level2 中已经验证过的 DHLink 参数。
        # 注意：第 1、2、4 关节含 offset，不能漏掉。
        self.L1 = rtb.DHLink(
            a=0.0,
            alpha=np.pi / 2,
            d=0.10,
            theta=0.0,
            qlim=[-np.pi / 2, np.pi / 2],
            offset=np.pi,
        )
        self.L2 = rtb.DHLink(
            a=0.150,
            alpha=np.pi,
            d=0.0,
            theta=0.0,
            offset=np.pi / 2,
        )
        self.L3 = rtb.DHLink(
            a=0.150,
            alpha=np.pi,
            d=0.0,
            theta=0.0,
        )
        self.L4 = rtb.DHLink(
            a=0.0,
            alpha=-np.pi / 2,
            d=0.058,
            theta=0.0,
            offset=-np.pi / 2,
        )
        self.L5 = rtb.DHLink(
            a=0.0,
            alpha=-np.pi / 2,
            d=0.080,
            theta=0.0,
        )
        self.L6 = rtb.DHLink(
            a=0.0,
            alpha=0.0,
            d=0.042,
            theta=0.0,
        )

        self.arm = rtb.DHRobot(
            [self.L1, self.L2, self.L3, self.L4, self.L5, self.L6],
            name="RobotArm",
        )

    def forward_kinematics(self, joint_angles: Sequence[float]) -> SE3:
        """正运动学：关节角 -> 末端位姿。"""
        q = np.asarray(joint_angles, dtype=float).reshape(6)
        return self.arm.fkine(q)

    def inverse_kinematics(
        self,
        target_pose: np.ndarray,
        q0: Optional[Sequence[float]] = None,
    ) -> list[np.ndarray]:
        """逆运动学：目标位姿 -> 关节角，返回所有解。"""
        T = SE3(np.asarray(target_pose, dtype=float))
        if q0 is None:
            q0 = np.zeros(6)
        q0 = np.asarray(q0, dtype=float).reshape(6)

        # 使用多个初始值尝试找到多个解
        initial_guesses = [
            q0,
            np.array([0, 0, 0, 0, 0, 0]),
            np.array([np.pi/2, 0, 0, 0, 0, 0]),
            np.array([0, np.pi/2, 0, 0, 0, 0]),
            np.array([0, 0, np.pi/2, 0, 0, 0]),
            np.array([0, 0, 0, np.pi/2, 0, 0]),
            np.array([0, 0, 0, 0, np.pi/2, 0]),
            np.array([0, 0, 0, 0, 0, np.pi/2]),
        ]

        solutions = []
        seen = set()
        for guess in initial_guesses:
            sol = self.arm.ikine_LM(T, q0=guess)
            if sol.success:
                q_rounded = tuple(np.round(sol.q, 4))
                if q_rounded not in seen:
                    solutions.append(sol.q)
                    seen.add(q_rounded)
                    if len(solutions) >= 4:  # 限制为最多4个解
                        break
        return solutions

    def jacobian(self, joint_angles: Sequence[float]) -> np.ndarray:
        """世界坐标系下几何雅可比矩阵。"""
        q = np.asarray(joint_angles, dtype=float).reshape(6)
        return self.arm.jacob0(q)

    def end_effector_velocity(
        self,
        joint_angles: Sequence[float],
        joint_velocities: Sequence[float],
    ) -> np.ndarray:
        """由雅可比矩阵计算末端速度 [vx, vy, vz, wx, wy, wz]^T。"""
        q = np.asarray(joint_angles, dtype=float).reshape(6)
        qd = np.asarray(joint_velocities, dtype=float).reshape(6)
        return self.jacobian(q) @ qd


class MujocoArmSim:
    """Mujoco 仿真包装类。"""

    def __init__(self, model_path: Optional[str] = None) -> None:
        self.model_path = self._resolve_model_path(model_path)
        self.model = mujoco.MjModel.from_xml_path(self._to_mujoco_path(self.model_path))
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = 0.002

    @staticmethod
    def _to_mujoco_path(path: Path) -> str | bytes:
        if os.name == "nt":
            return str(path).encode("mbcs")
        return str(path)

    @staticmethod
    def _resolve_model_path(model_path: Optional[str]) -> Path:
        """优先寻找脚本同目录下的 mujoco_xml/scene_pos.xml。"""
        if model_path is not None:
            path = Path(model_path)
            if not path.exists():
                raise FileNotFoundError(f"找不到 Mujoco 模型文件: {path}")
            return path

        candidates = [
            Path(__file__).resolve().parent / "mujoco_xml" / "scene_pos.xml",
            Path.cwd() / "mujoco_xml" / "scene_pos.xml",
            Path("./mujoco_xml/scene_pos.xml"),
        ]
        for path in candidates:
            if path.exists():
                return path
        raise FileNotFoundError(
            "未找到 scene_pos.xml，请确认模型位于脚本同级目录下的 mujoco_xml/scene_pos.xml"
        )

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)

    def set_joint_state(
        self,
        joint_angles: Sequence[float],
        joint_velocities: Optional[Sequence[float]] = None,
    ) -> None:
        q = np.asarray(joint_angles, dtype=float).reshape(6)
        self.data.qpos[:6] = q
        if joint_velocities is not None:
            qd = np.asarray(joint_velocities, dtype=float).reshape(6)
            self.data.qvel[:6] = qd
        mujoco.mj_forward(self.model, self.data)

    def get_body_pose(self, body_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id == -1:
            raise ValueError(f"Body '{body_name}' 不存在于 Mujoco 模型中")

        position = np.copy(self.data.body(body_id).xpos)
        quaternion = np.copy(self.data.body(body_id).xquat)
        rotation_matrix = np.copy(self.data.body(body_id).xmat).reshape(3, 3)
        return position, quaternion, rotation_matrix

    def jacobian(self, body_name: str) -> np.ndarray:
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id == -1:
            raise ValueError(f"Body '{body_name}' 不存在于 Mujoco 模型中")

        jac_pos = np.zeros((3, self.model.nv))
        jac_rot = np.zeros((3, self.model.nv))
        mujoco.mj_jacBody(self.model, self.data, jac_pos, jac_rot, body_id)
        return np.vstack([jac_pos, jac_rot])

    def get_body_velocity(self, body_name: str) -> Tuple[np.ndarray, np.ndarray]:
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id == -1:
            raise ValueError(f"Body '{body_name}' 不存在于 Mujoco 模型中")

        body_state = self.data.body(body_id)
        rotation_matrix = body_state.xmat.reshape(3, 3)
        # cvel 顺序为 [angular(局部), linear(局部)]，这里按当前脚本既有写法转回世界系。
        global_linear_velocity = rotation_matrix @ body_state.cvel[0:3]
        global_angular_velocity = rotation_matrix @ body_state.cvel[3:6]
        return global_linear_velocity, global_angular_velocity


class KinematicsExperiment:
    """将 level1 与 level2 的全部实验整合到一个脚本中。"""

    def __init__(self, model_path: Optional[str] = None) -> None:
        self.robot_rtb = RobotArmRTB()
        self.robot_mj = MujocoArmSim(model_path=model_path)
        self.end_effector_name = "link6"

        self.q_test = np.array(
            [np.pi / 4, -np.pi / 4, np.pi / 6, -np.pi / 3, np.pi / 4, -np.pi / 6],
            dtype=float,
        )
        self.qd_test = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=float)

    @staticmethod
    def _fmt(arr: np.ndarray, digits: int = 8) -> str:
        return np.array2string(arr, precision=digits, suppress_small=False)

    def run_level1(self, launch_teach: bool = True) -> None:
        print("=== Level 1: 基础正逆运动学实验 ===")

        # ---------- 实验1：正运动学 ----------
        print("\n[实验 1] 正运动学验证")
        T = self.robot_rtb.forward_kinematics(self.q_test)
        print(f"-> RTB 计算位置: {T.t}")
        print(f"-> RTB 计算旋转矩阵:\n{T.R}")

        self.robot_mj.set_joint_state(self.q_test)
        eff_pos, _, eff_rot = self.robot_mj.get_body_pose(self.end_effector_name)
        print(f"-> Mujoco 获取位置: {eff_pos}")
        print(f"-> Mujoco 获取旋转矩阵:\n{eff_rot}")

        # ---------- 实验2：单点逆运动学 ----------
        print("\n[实验 2] 单点逆运动学求解")
        target_pose = np.eye(4)
        target_pose[:3, 3] = [0.2, 0.2, 0.2]

        ik_solutions = self.robot_rtb.inverse_kinematics(target_pose)
        if ik_solutions:
            print(f"-> IK 求解成功，共找到 {len(ik_solutions)} 个解：")
            for i, sol in enumerate(ik_solutions, 1):
                print(f"  解 {i}: {np.round(sol, 4)}")
                verify_T = self.robot_rtb.forward_kinematics(sol)
                pos_error = np.linalg.norm(target_pose[:3, 3] - verify_T.t)
                print(f"    位置误差: {pos_error:.6f}")
        else:
            print("-> IK 求解失败，目标点可能超出工作空间或初值不合适。")

        if launch_teach:
            print("\n启动 RTB 交互式示教界面...")
            self.robot_rtb.arm.teach(self.q_test)

    def experiment_differential_kinematics(self) -> None:
        print("\n[实验 4] 微分运动学分析 (Jacobian)")
        J_rtb = self.robot_rtb.jacobian(self.q_test)
        eff_vel_rtb = self.robot_rtb.end_effector_velocity(self.q_test, self.qd_test)
        print(f"-> RTB 计算雅可比矩阵:\n{np.round(J_rtb, 4)}")
        print(f"-> RTB 末端线速度: {eff_vel_rtb[:3]}")
        print(f"-> RTB 末端角速度: {eff_vel_rtb[3:]}")

        self.robot_mj.set_joint_state(self.q_test, self.qd_test)
        J_mj = self.robot_mj.jacobian(self.end_effector_name)[:, :6]
        print(f"-> Mujoco 内部雅可比矩阵:\n{np.round(J_mj, 4)}")

    def experiment_rectangle_tracking(self) -> None:
        print("\n[实验 3] 连续轨迹跟踪仿真 (画矩形)")

        base_pose = np.eye(4)
        base_pose[:3, 3] = [0.2, 0.2, 0.2]
        offset = 0.05

        points = [base_pose.copy() for _ in range(4)]
        points[1][0, 3] += offset
        points[2][0, 3] += offset
        points[2][2, 3] += offset
        points[3][2, 3] += offset

        rectangle_solutions = []
        q_guess = np.zeros(6)
        print("-> 正在计算矩形轨迹的逆运动学解...")
        for i, pt in enumerate(points):
            sols = self.robot_rtb.inverse_kinematics(pt, q0=q_guess)
            if not sols:
                print(f"点 {i + 1} 求解失败！请检查工作空间或调整初值。")
                return
            sol = sols[0]  # 选择第一个解
            rectangle_solutions.append(sol)
            q_guess = sol

        rectangle_solutions = np.array(rectangle_solutions)

        print("-> 启动 Mujoco 仿真器...")
        self.robot_mj.reset()
        site_id = mujoco.mj_name2id(self.robot_mj.model, mujoco.mjtObj.mjOBJ_SITE, "marker")

        try:
            with mujoco.viewer.launch_passive(self.robot_mj.model, self.robot_mj.data) as viewer:
                segment_duration = 1.0
                start_time = time.time()
                index = 0

                while viewer.is_running():
                    if site_id != -1:
                        self.robot_mj.model.site_pos[site_id] = points[index][:3, 3]

                    self.robot_mj.data.qpos[:6] = rectangle_solutions[index]
                    mujoco.mj_forward(self.robot_mj.model, self.robot_mj.data)
                    viewer.sync()

                    if time.time() - start_time >= segment_duration:
                        index = (index + 1) % len(rectangle_solutions)
                        start_time = time.time()
        except Exception as exc:  # pragma: no cover
            print(f"Mujoco 仿真过程中止或发生异常: {exc}")

    def run_level2(self) -> None:
        print("=== Level 2: 轨迹规划与微分运动学实验 ===")
        self.experiment_differential_kinematics()
        self.experiment_rectangle_tracking()

    def run_all(self, launch_teach: bool = True) -> None:
        self.run_level1(launch_teach=launch_teach)
        print()
        self.run_level2()


if __name__ == "__main__":
    experiment = KinematicsExperiment()
    # 默认一次性运行 Level1 + Level2。
    # 若你只想跑 Level1，可改为 experiment.run_level1()
    # 若你只想跑 Level2，可改为 experiment.run_level2()
    experiment.run_all(launch_teach=True)
