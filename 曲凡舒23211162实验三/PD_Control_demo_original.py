import numpy as np
import roboticstoolbox as rtb
from spatialmath import SE3
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False

# =============================================================
# 实验一：PD控制实验
# 使用 PUMA560 + Robotics Toolbox 实现关节空间轨迹跟踪
# 控制律: tau = M(q)@(qdd_des + Kp*e + Kd*e_dot) + C(q,qd)@qd_des + G(q)
# =============================================================
puma = rtb.models.DH.Puma560()

# ---------- 期望轨迹定义（关节空间） ----------
def target_trajectory(t):
    """自定义三角函数轨迹，各关节频率/相位不同"""
    return np.array([0.6 * np.sin(0.4 * t),
                     0.4 * np.cos(0.6 * t),
                     0.3 * np.sin(0.5 * t + np.pi/4),
                     0.2 * np.cos(0.3 * t + np.pi/3),
                     0.25 * np.sin(0.35 * t),
                     0.15 * np.cos(0.45 * t)])

def target_velocity(t):
    """期望速度（解析导数）"""
    return np.array([0.24 * np.cos(0.4 * t),
                     -0.24 * np.sin(0.6 * t),
                     0.15 * np.cos(0.5 * t + np.pi/4),
                     -0.06 * np.sin(0.3 * t + np.pi/3),
                     0.0875 * np.cos(0.35 * t),
                     -0.0675 * np.sin(0.45 * t)])

def target_acceleration(t):
    """期望加速度（解析二阶导）"""
    return np.array([-0.096 * np.sin(0.4 * t),
                     -0.144 * np.cos(0.6 * t),
                     -0.075 * np.sin(0.5 * t + np.pi/4),
                     -0.018 * np.cos(0.3 * t + np.pi/3),
                     -0.030625 * np.sin(0.35 * t),
                     -0.030375 * np.cos(0.45 * t)])


def run_pd_control(Kp, Kd, sim_time=10.0, dt=0.01, q_init=None):
    """
    运行PD+计算力矩控制（Computed Torque Control）
    返回: time, q_history, qd_history, error_history, torque_history
    """
    steps = int(sim_time / dt)
    time = np.linspace(0, sim_time, steps)
    q = np.zeros(6) if q_init is None else q_init.copy()
    qd = np.zeros(6)

    q_history = np.zeros((steps, 6))
    qd_history = np.zeros((steps, 6))
    error_history = np.zeros((steps, 6))
    torque_history = np.zeros((steps, 6))

    for i in range(steps):
        t = time[i]

        q_des = target_trajectory(t)
        qd_des = target_velocity(t)
        qdd_des = target_acceleration(t)

        error = q_des - q
        error_dot = qd_des - qd

        M = puma.inertia(q)
        C = puma.coriolis(q, qd)
        G = puma.gravload(q)

        # PD+计算力矩控制律
        tau = M @ (qdd_des + Kp * error + Kd * error_dot) + C @ qd_des + G

        qdd = puma.accel(q, qd, tau)

        qd += qdd * dt
        q += qd * dt

        q_history[i, :] = q
        qd_history[i, :] = qd
        error_history[i, :] = error
        torque_history[i, :] = tau

    return time, q_history, qd_history, error_history, torque_history


# ---------- 实验参数 ----------
sim_time = 10.0
dt = 0.01

# 多组PD增益对比
gain_sets = [
    {"Kp": 50.0,  "Kd": 10.0,  "label": "低增益 (Kp=50, Kd=10)"},
    {"Kp": 200.0, "Kd": 30.0,  "label": "中增益 (Kp=200, Kd=30)"},
    {"Kp": 500.0, "Kd": 50.0,  "label": "高增益 (Kp=500, Kd=50)"},
]

# ---------- 运行多组实验 ----------
all_results = []
for gs in gain_sets:
    print(f"运行: {gs['label']}")
    time, q_hist, qd_hist, err_hist, tau_hist = run_pd_control(
        Kp=gs["Kp"], Kd=gs["Kd"], sim_time=sim_time, dt=dt
    )
    all_results.append({
        "config": gs,
        "time": time,
        "q": q_hist,
        "qd": qd_hist,
        "error": err_hist,
        "tau": tau_hist,
    })

joint_names = [f'Joint {j+1}' for j in range(6)]

# ============= 图1：关节角度跟踪曲线（以中增益为例） =============
mid_result = all_results[1]
plt.figure(figsize=(14, 8))
for j in range(6):
    plt.subplot(2, 3, j + 1)
    plt.plot(mid_result["time"], mid_result["q"][:, j], 'b-', label='Actual', linewidth=1.5)
    plt.plot(mid_result["time"],
             [target_trajectory(t)[j] for t in mid_result["time"]],
             'r--', label='Desired', linewidth=1.5)
    plt.title(f'{joint_names[j]} 跟踪曲线')
    plt.xlabel('Time (s)')
    plt.ylabel('Angle (rad)')
    plt.legend()
    plt.grid(True)
plt.suptitle('PD控制 — 关节角度跟踪曲线 (Kp=200, Kd=30)', fontsize=14)
plt.tight_layout()
plt.show()

# ============= 图2：跟踪误差曲线（多增益对比） =============
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
linestyles = ['-', '--', ':']

for j in range(6):
    ax = axes[j]
    for idx, result in enumerate(all_results):
        ax.plot(result["time"], result["error"][:, j],
                color=colors[idx], ls=linestyles[idx],
                label=gain_sets[idx]["label"], linewidth=1.5)
    ax.set_title(f'{joint_names[j]} 跟踪误差')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Error (rad)')
    ax.legend(fontsize=7)
    ax.grid(True)

plt.suptitle('PD控制 — 不同增益下关节跟踪误差对比', fontsize=14)
plt.tight_layout()
plt.show()

# ============= 图3：误差RMS柱状图 =============
rms_errors = []
for result in all_results:
    rms = np.sqrt(np.mean(result["error"]**2, axis=0))
    rms_errors.append(rms)

plt.figure(figsize=(10, 6))
x = np.arange(6)
width = 0.25
for idx in range(len(gain_sets)):
    plt.bar(x + idx * width, rms_errors[idx], width, label=gain_sets[idx]["label"])
plt.xlabel('Joint')
plt.ylabel('RMS Error (rad)')
plt.title('PD控制 — 不同增益下各关节RMS误差对比')
plt.xticks(x + width, joint_names)
plt.legend()
plt.grid(True, axis='y')
plt.tight_layout()
plt.show()

# ============= 图4：控制力矩曲线（中增益） =============
plt.figure(figsize=(12, 6))
for j in range(6):
    plt.plot(mid_result["time"], mid_result["tau"][:, j], label=joint_names[j])
plt.xlabel('Time (s)')
plt.ylabel('Torque (Nm)')
plt.title('PD控制 — 关节控制力矩 (Kp=200, Kd=30)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ============= 图5：末端执行器位置 =============
mid_ee_pos = np.zeros((len(mid_result["time"]), 3))
for i in range(len(mid_result["time"])):
    T = puma.fkine(mid_result["q"][i, :])
    mid_ee_pos[i, :] = T.t

plt.figure(figsize=(10, 6))
plt.plot(mid_result["time"], mid_ee_pos[:, 0], label='X')
plt.plot(mid_result["time"], mid_ee_pos[:, 1], label='Y')
plt.plot(mid_result["time"], mid_ee_pos[:, 2], label='Z')
plt.xlabel('Time (s)')
plt.ylabel('Position (m)')
plt.title('PD控制 — 末端执行器位置 (Kp=200, Kd=30)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ============= 图6：3D机器人仿真动画（Robotics Toolbox） =============
print("\n正在显示3D机器人仿真动画（puma.plot）...")
plt.close('all')
puma.plot(mid_result["q"], dt=0.01, block=False)
plt.show(block=True)

print("PD控制实验完成！")

# =============================================================
# 附加演示：任务空间位置控制（PID + 阻尼伪逆）
# 展示笛卡尔空间的定点位置控制
# =============================================================
print("\n" + "="*50)
print("附加：任务空间位置控制（PID + 阻尼伪逆）")
print("="*50)

T_target = SE3(0.6, 0.2, 0.3) * SE3.Rx(np.pi / 2)

Kp, Ki, Kd = 0.8, 0.01, 0.15
lambda_ = 0.02
max_qd = 2.0

q_current = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
integral = np.zeros(6)
prev_error = np.zeros(6)

steps = 500
q_hist_ts = np.zeros((steps, 6))
end_pos_hist = np.zeros((steps, 3))

for i in range(steps):
    T_current = puma.fkine(q_current)

    error = np.zeros(6)
    error[:3] = T_target.t - T_current.t
    angvec = T_current.angvec(T_target)
    if angvec is not None:
        error[3:] = angvec[1] * angvec[0]

    integral += error * dt
    derivative = (error - prev_error) / dt
    prev_error = error

    J = puma.jacob0(q_current)
    J_pinv = J.T @ np.linalg.inv(J @ J.T + lambda_**2 * np.eye(6))

    qd_desired = J_pinv @ (Kp * error + Ki * integral + Kd * derivative)
    qd_desired = np.clip(qd_desired, -max_qd, max_qd)

    q_current += qd_desired * dt
    end_pos = puma.fkine(q_current).t

    q_hist_ts[i, :] = q_current
    end_pos_hist[i, :] = end_pos

    if np.linalg.norm(error) < 0.001:
        steps = i + 1
        break

plt.figure(figsize=(12, 8))
plt.subplot(2, 1, 1)
plt.plot(q_hist_ts[:steps, :])
plt.xlabel('Time step')
plt.ylabel('Joint angles (rad)')
plt.title('任务空间位置控制 — 关节角度')
plt.legend([f'Joint {j + 1}' for j in range(6)])
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(end_pos_hist[:steps, 0], label='x')
plt.plot(end_pos_hist[:steps, 1], label='y')
plt.plot(end_pos_hist[:steps, 2], label='z')
plt.xlabel('Time step')
plt.ylabel('Position (m)')
plt.title('任务空间位置控制 — 末端位置')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print(f"  目标位姿: ({T_target.t[0]:.3f}, {T_target.t[1]:.3f}, {T_target.t[2]:.3f})")
print(f"  收敛步数: {steps}")
print("任务空间位置控制完成！")
