import numpy as np
import roboticstoolbox as rtb
from spatialmath import SE3
import matplotlib.pyplot as plt

# 设置中文字体，防止 matplotlib 绘图时出现乱码
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class Puma560Kinematics:
    """
    PUMA560 运动学实验核心类。
    采用面向对象编程范式，集成正运动学、逆运动学、雅可比计算及仿真验证。
    """
    def __init__(self):
        """
        初始化 PUMA560 机器人模型及手工 D-H 参数表。
        """
        # 调用 Robotics Toolbox 中的标准 PUMA560 模型作为参考标准
        self.robot = rtb.models.DH.Puma560()
        
        # 定义 PUMA560 的标准 D-H 参数表 (a_i, alpha_i, d_i, theta_offset)
        self.dh_params = np.array([
            [0.0, np.pi / 2, 0.6718, 0.0],
            [0.4318, 0.0, 0.0, 0.0],
            [0.0203, -np.pi / 2, 0.1500, 0.0],
            [0.0, np.pi / 2, 0.4318, 0.0],
            [0.0, -np.pi / 2, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ], dtype=float)

    @staticmethod
    def dh_transform(a, alpha, d, theta):
        """
        计算单个连杆的齐次变换矩阵。
        
        参数:
            a (float): 连杆长度
            alpha (float): 连杆扭转角
            d (float): 连杆偏移
            theta (float): 关节角
            
        返回:
            np.ndarray: 4x4 的齐次变换矩阵
        """
        ca, sa = np.cos(alpha), np.sin(alpha)
        ct, st = np.cos(theta), np.sin(theta)
        return np.array([
            [ct, -st * ca,  st * sa, a * ct],
            [st,  ct * ca, -ct * sa, a * st],
            [0.0, sa,       ca,      d],
            [0.0, 0.0,      0.0,     1.0],
        ], dtype=float)

    def forward_kinematics_manual(self, q):
        """
        利用手工 D-H 参数表计算机械臂末端正运动学位姿。
        
        参数:
            q (np.ndarray): 6维关节角度向量
            
        返回:
            np.ndarray: 末端执行器相对于基座的 4x4 齐次变换矩阵
        """
        if len(q) != 6:
            raise ValueError('PUMA560 需要 6 个关节角')

        T = np.eye(4)
        for i in range(6):
            a, alpha, d, offset = self.dh_params[i]
            T = T @ self.dh_transform(a, alpha, d, q[i] + offset)
        return T

    def jacobian_manual(self, q):
        """
        计算机械臂的基础雅可比矩阵 (几何雅可比)。
        
        参数:
            q (np.ndarray): 6维关节角度向量
            
        返回:
            np.ndarray: 6x6 的雅可比矩阵
        """
        T = np.eye(4)
        Ts = [T]
        for i in range(6):
            a, alpha, d, offset = self.dh_params[i]
            T = T @ self.dh_transform(a, alpha, d, q[i] + offset)
            Ts.append(T)

        J = np.zeros((6, 6), dtype=float)
        o_n = Ts[-1][:3, 3]
        for i in range(6):
            z_i = Ts[i][:3, 2]
            o_i = Ts[i][:3, 3]
            J[:3, i] = np.cross(z_i, o_n - o_i)  # 线速度部分
            J[3:, i] = z_i                       # 角速度部分
        return J

    def _pose_error(self, target_T, current_T):
        """
        计算当前位姿与目标位姿之间的位姿误差（含位置与姿态）。
        """
        dp = target_T[:3, 3] - current_T[:3, 3]
        R_err = current_T[:3, :3].T @ target_T[:3, :3]
        axis = np.array([R_err[2, 1] - R_err[1, 2],
                         R_err[0, 2] - R_err[2, 0],
                         R_err[1, 0] - R_err[0, 1]]) * 0.5
        sin_theta = np.linalg.norm(axis)
        cos_theta = (np.trace(R_err) - 1.0) / 2.0
        theta = np.arctan2(sin_theta, cos_theta)
        if sin_theta > 1e-8:
            axis = axis / sin_theta
        else:
            axis = np.zeros(3)
        return np.concatenate((dp, axis * theta))

    def inverse_kinematics_numerical(self, target_pose, q0, max_iter=200, tol=1e-6, damping=1e-2):
        """
        使用阻尼最小二乘法 (Levenberg-Marquardt) 计算机械臂逆运动学。
        
        参数:
            target_pose (np.ndarray): 目标 4x4 齐次变换矩阵
            q0 (np.ndarray): 初始关节角猜测值
            max_iter (int): 最大迭代次数
            tol (float): 误差容忍度
            damping (float): 阻尼系数
            
        返回:
            tuple: (求解的关节角度 np.ndarray, 是否成功 bool)
        """
        q = np.array(q0, dtype=float)
        for _ in range(max_iter):
            T_cur = self.forward_kinematics_manual(q)
            error = self._pose_error(target_pose, T_cur)
            err_norm = np.linalg.norm(error)
            
            if err_norm < tol:
                return q, True

            J = self.jacobian_manual(q)
            JJt = J @ J.T
            # 阻尼最小二乘求解增量
            dq = J.T @ np.linalg.solve(JJt + (damping**2) * np.eye(6), error)

            # 线搜索 (Line Search)
            alpha = 1.0
            q_new = q + alpha * dq
            new_err_norm = np.linalg.norm(self._pose_error(target_pose, self.forward_kinematics_manual(q_new)))

            while new_err_norm > err_norm and alpha > 1e-3:
                alpha *= 0.5
                q_new = q + alpha * dq
                new_err_norm = np.linalg.norm(self._pose_error(target_pose, self.forward_kinematics_manual(q_new)))

            q = q_new
            if np.linalg.norm(alpha * dq) < tol:
                break

        final_error = np.linalg.norm(self._pose_error(target_pose, self.forward_kinematics_manual(q)))
        return q, final_error < tol

    @staticmethod
    def pose_from_rpy_xyz(x, y, z, roll=0.0, pitch=0.0, yaw=0.0):
        """
        生成一个末端位姿齐次矩阵，使用 RPY 旋转顺序 Z-Y-X。
        """
        pose = SE3.Rz(yaw) * SE3.Ry(pitch) * SE3.Rx(roll)
        pose.A[0, 3] = x
        pose.A[1, 3] = y
        pose.A[2, 3] = z
        return pose.A

    def inverse_kinematics_rtb(self, target_pose, q0):
        """
        使用 Robotics Toolbox 的逆运动学求解器计算关节角。
        """
        sol = self.robot.ikine_LM(target_pose, q0=q0, ilimit=200)
        return np.array(sol.q), sol.success

    def compare_inverse_kinematics(self, target_pose, q0):
        """
        对比手工数值逆运动学和 RTB 逆运动学的求解结果。
        """
        q_manual, ok_manual = self.inverse_kinematics_numerical(target_pose, q0)
        q_rtb, ok_rtb = self.inverse_kinematics_rtb(target_pose, q0)

        T_manual = self.forward_kinematics_manual(q_manual)
        T_rtb = self.forward_kinematics_manual(q_rtb)

        pos_err_manual = np.linalg.norm(target_pose[:3, 3] - T_manual[:3, 3])
        pos_err_rtb = np.linalg.norm(target_pose[:3, 3] - T_rtb[:3, 3])
        ori_err_manual = np.linalg.norm(self._pose_error(target_pose, T_manual)[3:])
        ori_err_rtb = np.linalg.norm(self._pose_error(target_pose, T_rtb)[3:])

        print("手工数值逆运动学:")
        print("  success:", ok_manual)
        print("  q (deg):", np.round(np.rad2deg(q_manual), 4))
        print(f"  位置误差: {pos_err_manual:.6e} m, 姿态误差: {ori_err_manual:.6e} rad")

        print("RTB 逆运动学:")
        print("  success:", ok_rtb)
        print("  q (deg):", np.round(np.rad2deg(q_rtb), 4))
        print(f"  位置误差: {pos_err_rtb:.6e} m, 姿态误差: {ori_err_rtb:.6e} rad")

        return q_manual, q_rtb

    def experiment_4_pose_sequence(self, pose_list, q0=None):
        """
        给定一组末端空间位姿，计算关节角并让机械臂按顺序运动。
        """
        if q0 is None:
            q0 = np.zeros(6)

        print("========== 实验 4: 末端位姿顺序轨迹跟踪 ==========")
        q_waypoints = []
        q_current = q0.copy()

        for idx, target in enumerate(pose_list):
            print(f"\n目标点 {idx+1} 位姿:")
            q_sol, success = self.inverse_kinematics_numerical(target, q_current)
            if not success:
                print("  手工逆运动学失败，尝试 RTB 逆运动学...")
                q_sol, success = self.inverse_kinematics_rtb(target, q_current)

            if not success:
                print(f"  目标点 {idx+1} 求解失败，跳过。")
                continue

            q_waypoints.append(q_sol)
            q_current = q_sol
            print(f"  求解成功，关节角 (deg): {np.round(np.rad2deg(q_sol), 4)}")

        if len(q_waypoints) < 2:
            print("轨迹点数量不足，无法生成运动。")
            return

        print("\n生成关节空间插值轨迹并可视化... ")
        full_trajectory = []
        for i in range(len(q_waypoints) - 1):
            traj = rtb.jtraj(q_waypoints[i], q_waypoints[i+1], 40).q
            full_trajectory.extend(traj)

        self.robot.plot(np.array(full_trajectory), backend='pyplot', block=True, dt=0.05)
        print("轨迹运动完成。\n")

    # ================= 实验验证模块 =================

    def experiment_1_fk_verify(self):
        """
        实验一：正运动学推导与验证。
        验证手工计算结果与 RTB 软件包计算结果的差异。
        """
        print("========== 实验 1: 正运动学验证 ==========")
        q_test = np.array([0.0, -np.pi / 4, np.pi / 4, 0.0, np.pi / 6, 0.0])
        
        T_manual = self.forward_kinematics_manual(q_test)
        T_rtb = self.robot.fkine(q_test).A
        
        pos_err = np.linalg.norm(T_manual[:3, 3] - T_rtb[:3, 3])
        print("设定的关节角度 (rad):", np.round(q_test, 4))
        print("手工推导末端位置:", np.round(T_manual[:3, 3], 6))
        print("RTB 计算末端位置:", np.round(T_rtb[:3, 3], 6))
        print(f"位置计算误差: {pos_err:.6e} m\n")

    def experiment_2_joint_sweep(self, joint_idx=1, steps=50):
        """
        实验二：单关节扫描动画与位置跟踪。
        让某个关节的角度在允许的范围内，从最小值到最大值逐渐增加。
        """
        print(f"========== 实验 2: 关节 {joint_idx+1} 范围扫描与可视化 ==========")
        q0 = np.zeros(6)
        # 获取允许的关节极值
        qmin, qmax = self.robot.qlim[0][joint_idx], self.robot.qlim[1][joint_idx]
        q_values = np.linspace(qmin, qmax, steps)
        
        trajectories = []
        positions = []

        for val in q_values:
            q = q0.copy()
            q[joint_idx] = val
            trajectories.append(q)
            positions.append(self.forward_kinematics_manual(q)[:3, 3])

        positions = np.array(positions)
        
        # 绘制末端 3D 轨迹曲线
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'r-', linewidth=2)
        ax.set_title(f'关节 {joint_idx+1} 扫描末端轨迹')
        ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.set_zlabel('Z (m)')
        plt.show()

        # 调用 RTB 可视化机械臂运动
        print("正在播放机械臂运动动画...")
        self.robot.plot(np.array(trajectories), backend='pyplot', block=True, dt=0.05)
        print("动画播放结束。\n")

    def experiment_3_ik_rectangle(self):
        """
        实验三：逆运动学与空间矩形轨迹规划。
        给定空间中的4个点（构成矩形），进行逆解计算并让末端顺次运动。
        """
        print("========== 实验 3: 逆运动学与矩形轨迹跟踪 ==========")
        
        # 定义基准起始位姿
        start_pose = np.eye(4)
        start_pose[:3, :3] = SE3.Ry(np.pi/2).A[:3, :3] # 保证末端朝下或合适姿态
        start_pose[:3, 3] = [0.4, 0.2, 0.4]
        
        offset = 0.15
        p1 = start_pose.copy()
        
        p2 = p1.copy()
        p2[0, 3] += offset # X轴偏移
        
        p3 = p2.copy()
        p3[2, 3] += offset # Z轴偏移
        
        p4 = p1.copy()
        p4[2, 3] += offset # 回到起始 X，保留 Z 偏移
        
        rect_points = [p1, p2, p3, p4, p1]
        
        q_init = np.array([0, 0, 0, 0, 0, 0])
        q_waypoints = []
        
        print("计算矩形轨迹的逆运动学解...")
        for idx, target in enumerate(rect_points):
            # 使用前面自定义的数值法求解逆运动学
            q_sol, success = self.inverse_kinematics_numerical(target, q_init)
            if not success:
                # 如果自定义方法失败，尝试使用 RTB 的 ikine_LM 方法
                rtb_sol = self.robot.ikine_LM(target, q0=q_init)
                if rtb_sol.success:
                    q_sol = rtb_sol.q
                    success = True
                    print(f"  点 {idx+1} 使用 RTB 求解成功! 关节角: {np.round(q_sol, 4)}")
                else:
                    print(f"  点 {idx+1} 求解失败，可能超出工作空间。")
                    continue
            if success:
                print(f"  点 {idx+1} 求解成功! 关节角: {np.round(q_sol, 4)}")
                q_waypoints.append(q_sol)
                q_init = q_sol # 用上一个解作为下一个点的种子，保证平滑
        
        if len(q_waypoints) > 1:
            print("生成关节空间插值轨迹并进行可视化仿真...")
            full_trajectory = []
            for i in range(len(q_waypoints) - 1):
                # 生成五次多项式插值轨迹，每段 40 个点
                traj = rtb.jtraj(q_waypoints[i], q_waypoints[i+1], 40).q
                full_trajectory.extend(traj)
                
            self.robot.plot(np.array(full_trajectory), backend='pyplot', block=True, dt=0.05)
            print("矩形轨迹追踪完成。\n")

if __name__ == '__main__':
    # 实例化并执行完整实验流程
    exp = Puma560Kinematics()
    
    # 执行作业 1：正运动学校验
    exp.experiment_1_fk_verify()
    
    # 执行作业 2：单关节扫描
    exp.experiment_2_joint_sweep(joint_idx=1, steps=40)
    
    # 执行作业 3：逆运动学矩形轨迹控制
    exp.experiment_3_ik_rectangle()