import os
import sys
import matplotlib.pyplot as plt
import roboticstoolbox as rtb
import numpy as np
import mujoco
import mujoco.viewer
import time
from spatialmath import SE3


def _mujoco_path(path: str) -> str | bytes:
    return path.encode('mbcs') if os.name == 'nt' else path


def roboticstoolbox_test():
    """
    仅测试roboticstoolbox环境
    """
    l1 = rtb.DHLink(a=0, alpha=np.pi / 2, d=0.10, theta=0)
    l2 = rtb.DHLink(a=0.2, alpha=0, d=0.10, theta=0)
    robot = rtb.DHRobot([l1, l2])
    q1 = robot.q
    q2 = robot.q + [6.28, 0]
    qt = rtb.jtraj(q1, q2, 100)
    robot.plot(qt.q, backend='pyplot', block=True)
    plt.close()


def puma560_dh_params():
    """
    PUMA560 的标准 D-H 参数表（基于 Roboticstoolbox Puma560 模型）。
    采用经典 D-H 参数，坐标系定义如下：
    - z_i 为第 i 个关节轴
    - x_i 与上一连杆垂直，指向下一连杆

    表格格式： [a_i, alpha_i, d_i, theta_offset]
    """
    return np.array([
        [0.0, np.pi / 2, 0.67183, 0.0],   # joint 1
        [0.4318, 0.0, 0.0, 0.0],           # joint 2
        [0.0203, -np.pi / 2, 0.15005, 0.0],# joint 3
        [0.0, np.pi / 2, 0.4318, 0.0],     # joint 4
        [0.0, -np.pi / 2, 0.0, 0.0],       # joint 5
        [0.0, 0.0, 0.0, 0.0],              # joint 6
    ], dtype=float)


def dh_transform(a, alpha, d, theta):
    ca = np.cos(alpha)
    sa = np.sin(alpha)
    ct = np.cos(theta)
    st = np.sin(theta)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0, sa,       ca,      d],
        [0.0, 0.0,      0.0,     1.0],
    ], dtype=float)


def fkine_dh(q, dh_params=None):
    if dh_params is None:
        dh_params = puma560_dh_params()
    if len(q) != 6:
        raise ValueError('PUMA560 需要 6 个关节角')

    T = np.eye(4)
    for i in range(6):
        a, alpha, d, offset = dh_params[i]
        T = T @ dh_transform(a, alpha, d, q[i] + offset)
    return T


def fkine_error(T_ref, T_test):
    dp = T_ref[:3, 3] - T_test[:3, 3]
    R_err = T_test[:3, :3].T @ T_ref[:3, :3]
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
    orientation_error = axis * theta
    return np.linalg.norm(dp), np.linalg.norm(orientation_error)


def jacobian_dh(q, dh_params=None):
    if dh_params is None:
        dh_params = puma560_dh_params()
    T = np.eye(4)
    Ts = [T]
    for i in range(6):
        a, alpha, d, offset = dh_params[i]
        T = T @ dh_transform(a, alpha, d, q[i] + offset)
        Ts.append(T)

    J = np.zeros((6, 6), dtype=float)
    o_n = Ts[-1][:3, 3]
    for i in range(6):
        z_i = Ts[i][:3, 2]
        o_i = Ts[i][:3, 3]
        J[:3, i] = np.cross(z_i, o_n - o_i)
        J[3:, i] = z_i
    return J


def pose_difference(target, actual):
    dp = target[:3, 3] - actual[:3, 3]
    R_err = actual[:3, :3].T @ target[:3, :3]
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


def ikine_numerical(target_pose, q0, max_iter=200, tol=1e-6, damping=1e-2):
    q = np.array(q0, dtype=float)
    for i in range(max_iter):
        T_cur = fkine_dh(q)
        error = pose_difference(target_pose, T_cur)
        err_norm = np.linalg.norm(error)
        if err_norm < tol:
            return q, True

        J = jacobian_dh(q)
        JJt = J @ J.T
        dq = J.T @ np.linalg.solve(JJt + (damping**2) * np.eye(6), error)

        alpha = 1.0
        q_new = q + alpha * dq
        T_new = fkine_dh(q_new)
        new_err_norm = np.linalg.norm(pose_difference(target_pose, T_new))

        while new_err_norm > err_norm and alpha > 1e-3:
            alpha *= 0.5
            q_new = q + alpha * dq
            T_new = fkine_dh(q_new)
            new_err_norm = np.linalg.norm(pose_difference(target_pose, T_new))

        q = q_new
        if np.linalg.norm(alpha * dq) < tol:
            break

    final_error = np.linalg.norm(pose_difference(target_pose, fkine_dh(q)))
    return q, final_error < tol


def find_multiple_ik_solutions(target_pose, seeds):
    solutions = []
    for seed in seeds:
        q_sol, success = ikine_numerical(target_pose, seed)
        if not success:
            continue
        duplicate = False
        for q_existing in solutions:
            if np.linalg.norm(np.unwrap(q_sol - q_existing)) < 1e-3:
                duplicate = True
                break
        if not duplicate:
            solutions.append(q_sol)
    return solutions


def puma560_forward_kinematics_test():
    robot = rtb.models.DH.Puma560()
    q_test = np.array([0.0, -np.pi / 4, np.pi / 4, 0.0, np.pi / 6, 0.0])

    T_manual = fkine_dh(q_test)
    T_rtb = robot.fkine(q_test).A

    pos_err, ori_err = fkine_error(T_rtb, T_manual)
    print('PUMA560 D-H 正运动学测试')
    print('关节角 (rad):', q_test)
    print('手工推导末端齐次矩阵:\n', T_manual)
    print('软件包计算末端齐次矩阵:\n', T_rtb)
    print(f'位置误差: {pos_err:.6e} m, 姿态误差: {ori_err:.6e} rad')

    qt = rtb.jtraj(q_test, q_test + np.array([0.0, 0.3, -0.2, 0.1, -0.2, 0.0]), 100)
    robot.plot(qt.q, backend='pyplot', block=True)
    plt.title('PUMA560 关节轨迹运动')
    plt.show()


def puma560_joint_sweep_demo(joint_index=1):
    robot = rtb.models.DH.Puma560()
    q0 = np.zeros(6)
    qlim = robot.qlim[joint_index]
    q_values = np.linspace(qlim[0], qlim[1], 60)
    manual_positions = []
    package_positions = []
    joint_trajectories = []

    for q_val in q_values:
        q = q0.copy()
        q[joint_index] = q_val
        joint_trajectories.append(q)
        manual_positions.append(fkine_dh(q)[:3, 3])
        package_positions.append(robot.fkine(q).A[:3, 3])

    manual_positions = np.array(manual_positions)
    package_positions = np.array(package_positions)
    print('关节扫描演示: joint', joint_index + 1)
    print('手工计算末端位置前后对比, 最大位置误差:',
          np.max(np.linalg.norm(manual_positions - package_positions, axis=1)))

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(manual_positions[:, 0], manual_positions[:, 1], manual_positions[:, 2], 'r-', label='手工 D-H')
    ax.plot(package_positions[:, 0], package_positions[:, 1], package_positions[:, 2], 'b--', label='软件包')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(f'PUMA560 关节 {joint_index + 1} 扫描末端轨迹')
    ax.legend()
    plt.show()

    robot.plot(np.array(joint_trajectories), backend='pyplot', block=True)
    plt.show()


def puma560_inverse_kinematics_test():
    robot = rtb.models.DH.Puma560()
    q_target = np.array([0.5, -0.6, 0.8, -0.4, 0.7, 0.2])
    target_pose = robot.fkine(q_target).A

    q_init = np.zeros(6)
    q_solution, success = ikine_numerical(target_pose, q_init)
    if not success:
        raise RuntimeError('自定义逆运动学求解失败')

    package_solution = robot.ikine_LM(SE3(target_pose), q_init, mask=[1, 1, 1, 1, 1, 1])
    print('PUMA560 逆运动学测试')
    print('目标末端坐标系:\n', target_pose)
    print('手工逆运动学求解结果 (rad):', q_solution)
    print('软件包逆运动学求解结果 (rad):', package_solution.q)
    print('手工末端位置误差:', np.linalg.norm(fkine_dh(q_solution)[:3, 3] - target_pose[:3, 3]))
    print('软件包末端位置误差:', np.linalg.norm(robot.fkine(package_solution.q).A[:3, 3] - target_pose[:3, 3]))

    seeds = [np.zeros(6), q_target, np.array([0.1, -1.0, 0.5, 0.0, 0.5, 0.0]),
             np.array([1.5, 0.5, -1.0, 1.0, -0.5, 1.0])]
    solutions = find_multiple_ik_solutions(target_pose, seeds)
    print('找到的不同逆解数量:', len(solutions))
    for idx, q_sol in enumerate(solutions, start=1):
        print(f'  解 {idx}:', np.round(q_sol, 6))

    waypoints = [SE3(0.4, 0.0, 0.5) * SE3.Rz(np.pi/4),
                 SE3(0.3, 0.1, 0.4) * SE3.Rz(np.pi/2),
                 SE3(0.35, -0.1, 0.45) * SE3.Rx(np.pi/6)]
    q_path = []
    for target in waypoints:
        q_sol, success = ikine_numerical(target.A, q_init)
        if not success:
            print('路径点逆解失败', target)
            continue
        q_path.append(q_sol)
        q_init = q_sol
    if q_path:
        q_path = np.array(q_path)
        robot.plot(q_path, backend='pyplot', block=True)
        plt.title('PUMA560 逆运动学路径运动')
        plt.show()


def _mujoco_path(path: str) -> str | bytes:
    return path.encode('mbcs') if os.name == 'nt' else path


def mujoco_test():
    """
    仅测试mujoco环境（纯关节角 kinematics 显示，避免物理控制抖动）。
    """
    model = mujoco.MjModel.from_xml_path(_mujoco_path('./mujoco_xml/scene_pos.xml'))
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    model.opt.timestep = 0.005
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.distance = 1

    q_target = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q_initial = data.qpos[:6].copy()
    n_ramp = 200
    step = 0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            if step < n_ramp:
                alpha = (step + 1) / n_ramp
                q_current = (1 - alpha) * q_initial + alpha * q_target
            else:
                q_current = q_target

            data.qpos[:6] = q_current
            mujoco.mj_forward(model, data)
            viewer.sync()
            step += 1


def mujoco_position_control_demo():
    """
    通过 MuJoCo 位置控制器驱动机械臂关节到目标姿态
    """
    model = mujoco.MjModel.from_xml_path(_mujoco_path('./mujoco_xml/arm_pos.xml'))
    data = mujoco.MjData(model)
    model.opt.timestep = 0.005
    data.qpos[:6] = np.zeros(6)
    mujoco.mj_forward(model, data)

    q_target = np.array([0.2, -0.5, 0.8, 0.0, 0.5, -0.2], dtype=np.float64)
    n_steps = 300

    with mujoco.viewer.launch_passive(model, data) as viewer:
        for step in range(n_steps):
            if not viewer.is_running():
                break

            alpha = step / (n_steps - 1)
            data.ctrl[:] = (1 - alpha) * np.zeros(6) + alpha * q_target
            mujoco.mj_step(model, data)
            viewer.sync()

        # 运行完成后保持窗口打开，直到用户手动关闭
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()


def print_usage():
    print('Usage: python environment_test.py [mode]')
    print('mode:')
    print('  robot          - 运行 roboticstoolbox 环境测试')
    print('  puma           - 运行 PUMA560 D-H 正运动学对比测试')
    print('  sweep          - 扫描某个关节末端轨迹并对比软件包结果')
    print('  ik             - 运行 PUMA560 逆运动学求解与路径测试')
    print('  mujoco         - 运行 MuJoCo 位置控制仿真')
    print('  default        - 运行 MuJoCo 场景测试 (默认)')


if __name__ == '__main__':
    if len(sys.argv) == 1:
        mujoco_test()
    else:
        mode = sys.argv[1].lower()
        if mode == 'robot':
            roboticstoolbox_test()
        elif mode == 'puma':
            puma560_forward_kinematics_test()
        elif mode == 'sweep':
            puma560_joint_sweep_demo(joint_index=1)
        elif mode == 'ik':
            puma560_inverse_kinematics_test()
        elif mode == 'mujoco':
            mujoco_position_control_demo()
        else:
            print_usage()