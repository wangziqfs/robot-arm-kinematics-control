"""
实验三：PD 位置控制 vs 阻抗控制对比实验
=========================================

对应要求：【对比位置控制、阻抗控制在无接触任务中的性能差异】

本脚本在笛卡尔空间定点运动任务下，分别运行：
1. PD 位置控制（Robotics Toolbox + PUMA560，任务空间 PID + 阻尼伪逆）
2. 阻抗控制（MuJoCo + 6DoF 机械臂，笛卡尔空间阻抗控制）

对比指标：位置误差收敛曲线、控制力矩幅值、稳态误差、响应特性。

运行示例：
    python compare_pd_impedance.py
    python compare_pd_impedance.py --duration 6 --offset 0.08
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt

try:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "SimSun"]
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    plt.rcParams["font.family"] = "sans-serif"


# ========================================================================
#  数据容器
# ========================================================================

@dataclass
class ControlResult:
    """一次位置控制实验的完整记录。"""
    name: str
    time: np.ndarray
    ee_pos: np.ndarray       # (N, 3)  末端位置
    target_pos: np.ndarray   # (3,)    期望位置（常量）
    pos_error: np.ndarray    # (N, 3)
    error_norm: np.ndarray   # (N,)
    tau: np.ndarray          # (N, nv) 关节力矩
    q: np.ndarray            # (N, nv) 关节角度
    converged: bool = False
    settle_time: float = 0.0
    metrics: Dict[str, float] = field(default_factory=dict)


# ========================================================================
#  第一部分：PD 位置控制（Robotics Toolbox PUMA560）
# ========================================================================

def run_pd_task_space_pid(
    target_pos: np.ndarray,
    sim_time: float,
    dt: float,
    Kp: float = 0.8,
    Ki: float = 0.01,
    Kd: float = 0.15,
    lambda_: float = 0.02,
    max_qd: float = 2.0,
    tau_limit: float = 250.0,
) -> ControlResult:
    """任务空间 PID 位置控制（阻尼伪逆 + 力矩前馈）。"""
    import roboticstoolbox as rtb

    robot = rtb.models.DH.Puma560()
    nv = 6
    steps = int(sim_time / dt)
    time = np.linspace(0, sim_time, steps)

    q = np.zeros(nv)
    qd = np.zeros(nv)
    integral = np.zeros(3)
    prev_pos_error = np.zeros(3)

    ee_hist = np.zeros((steps, 3))
    err_hist = np.zeros((steps, 3))
    err_norm_hist = np.zeros(steps)
    tau_hist = np.zeros((steps, nv))
    q_hist = np.zeros((steps, nv))

    for i in range(steps):
        T = robot.fkine(q)
        ee_pos = T.t

        pos_error = target_pos - ee_pos
        integral += pos_error * dt
        derivative = (pos_error - prev_pos_error) / dt
        prev_pos_error = pos_error.copy()

        J = robot.jacob0(q)
        J_pos = J[:3, :]
        JJt = J_pos @ J_pos.T
        reg = lambda_**2
        J_pinv = J_pos.T @ np.linalg.inv(JJt + reg * np.eye(3))

        qd_des = J_pinv @ (Kp * pos_error + Ki * integral + Kd * derivative)
        qd_des = np.clip(qd_des, -max_qd, max_qd)

        qdd_des = np.clip((qd_des - qd) / dt, -20.0, 20.0)
        M = robot.inertia(q)
        C = robot.coriolis(q, qd)
        G = robot.gravload(q)
        tau = M @ qdd_des + C @ qd + G
        tau = np.clip(tau, -tau_limit, tau_limit)

        qdd = robot.accel(q, qd, tau)
        qd += qdd * dt
        q += qdd * dt * 0.5 + qd * dt * 0.5

        ee_hist[i] = ee_pos
        err_hist[i] = pos_error
        err_norm_hist[i] = np.linalg.norm(pos_error)
        tau_hist[i] = tau
        q_hist[i] = q

    result = ControlResult(
        name="PD Task-Space PID",
        time=time, ee_pos=ee_hist, target_pos=target_pos,
        pos_error=err_hist, error_norm=err_norm_hist,
        tau=tau_hist, q=q_hist,
    )
    result.metrics = compute_metrics(result, "PD")
    _detect_settle(result, pos_threshold=0.005 * np.linalg.norm(target_pos - robot.fkine(np.zeros(6)).t))
    return result


# ========================================================================
#  第二部分：阻抗控制（MuJoCo）
# ========================================================================

def run_impedance_experiment(
    target_pose_7dof: np.ndarray,
    sim_time: float,
    dt: float,
    model_path: str,
    preset_name: str = "medium",
    ee_body_name: Optional[str] = None,
    tau_max: float = 80.0,
) -> ControlResult:
    """使用 MuJoCo 机械臂模型运行笛卡尔空间阻抗控制。"""
    from pathlib import Path as _Path
    sys.path.insert(0, str(_Path(__file__).parent))
    from ImpedanceController import ImpedancePreset, MujocoArmSim, build_presets, normalize_quat

    presets = build_presets()
    if preset_name not in presets:
        preset = ImpedancePreset(
            name=preset_name,
            md_diag=np.array([0, 0, 0, 0, 0, 0]),
            bd_diag=np.array([42, 42, 42, 6, 6, 6]),
            kd_diag=np.array([1000, 1000, 1000, 130, 130, 130]),
            tau_max=tau_max,
        )
    else:
        preset = presets[preset_name]

    sim = MujocoArmSim(
        model_path=model_path, preset=preset,
        ee_body_name=ee_body_name, timestep=dt,
    )

    target_pose_7dof = target_pose_7dof.copy()
    target_pose_7dof[3:] = normalize_quat(target_pose_7dof[3:])
    sim.set_target_pose(target_pose_7dof)

    steps = int(sim_time / dt)
    time_log: List[float] = []
    ee_pos_log: List[np.ndarray] = []
    err_log: List[np.ndarray] = []
    err_norm_log: List[float] = []
    tau_log: List[np.ndarray] = []
    q_log: List[np.ndarray] = []

    for _ in range(steps):
        tau, debug = sim.step()
        ee_pos, _ = sim.get_ee_pose()
        pos_err = debug["pos_error"].copy()

        time_log.append(float(sim.data.time))
        ee_pos_log.append(ee_pos)
        err_log.append(pos_err)
        err_norm_log.append(float(np.linalg.norm(pos_err)))
        tau_log.append(tau.copy())
        q_log.append(sim.data.qpos.copy())

    target_pos = target_pose_7dof[:3]
    result = ControlResult(
        name=f"Impedance ({preset_name})",
        time=np.asarray(time_log), ee_pos=np.asarray(ee_pos_log),
        target_pos=target_pos, pos_error=np.asarray(err_log),
        error_norm=np.asarray(err_norm_log), tau=np.asarray(tau_log),
        q=np.asarray(q_log),
    )
    result.metrics = compute_metrics(result, "IMP")
    _detect_settle(result, pos_threshold=0.005)
    return result


# ========================================================================
#  指标计算与公共工具
# ========================================================================

def compute_metrics(result: ControlResult, prefix: str) -> Dict[str, float]:
    """计算一组位置控制实验的量化指标。"""
    pos_err_norm = result.error_norm
    tau_abs = np.abs(result.tau)
    last = max(1, int(0.15 * len(pos_err_norm)))
    return {
        f"{prefix}_mean_pos_err_m": float(np.mean(pos_err_norm)),
        f"{prefix}_max_pos_err_m": float(np.max(pos_err_norm)),
        f"{prefix}_final_pos_err_m": float(pos_err_norm[-1]),
        f"{prefix}_steady_pos_err_m": float(np.mean(pos_err_norm[-last:])),
        f"{prefix}_mean_torque_Nm": float(np.mean(tau_abs)),
        f"{prefix}_max_torque_Nm": float(np.max(tau_abs)),
        f"{prefix}_final_torque_Nm": float(np.mean(tau_abs[-last:])),
    }


def _detect_settle(result: ControlResult, pos_threshold: float) -> None:
    """检测收敛时间（进入并保持在阈值带内）。"""
    n = len(result.error_norm)
    if n < 10:
        result.settle_time = result.time[-1] if n > 0 else 0.0
        return
    settled = result.error_norm < pos_threshold
    settle_idx = 0
    for i in range(1, n):
        if not settled[i-1] and settled[i]:
            if np.all(settled[i:]):
                settle_idx = i
                break
    result.settle_time = result.time[settle_idx] if settle_idx > 0 else result.time[-1]
    result.converged = settle_idx > 0 and settle_idx < n - 1


# ========================================================================
#  绘图（弹窗显示，不保存）
# ========================================================================

def plot_comparison(pd_result: ControlResult, imp_result: ControlResult) -> None:
    """生成 PD 与阻抗控制的对比图。"""

    # 图1：位置误差收敛对比
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(pd_result.time, pd_result.error_norm, "b-", linewidth=1.8, label="PD Task-Space PID")
    ax.plot(imp_result.time, imp_result.error_norm, "r-", linewidth=1.8,
            label=f"Impedance Control ({imp_result.name})")
    ax.axhline(0.005, color="gray", linestyle="--", linewidth=0.8, alpha=0.6, label="5 mm band")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position error norm (m)")
    ax.set_title("Position Error Convergence: PD vs Impedance Control  【对比位置控制、阻抗控制在无接触任务中的性能差异】")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    plt.show()

    # 图2：末端位置轨迹对比
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    ax = axes[0]
    ax.plot(pd_result.time, pd_result.ee_pos[:, 0], "b-", label="X (PD)", linewidth=1.5)
    ax.plot(pd_result.time, pd_result.ee_pos[:, 1], "b--", label="Y (PD)", linewidth=1.5)
    ax.plot(pd_result.time, pd_result.ee_pos[:, 2], "b:", label="Z (PD)", linewidth=1.5)
    ax.set_ylabel("Position (m)")
    ax.set_title("PD Task-Space PID: End-Effector Position")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(ncol=3)
    ax = axes[1]
    ax.plot(imp_result.time, imp_result.ee_pos[:, 0], "r-", label="X (Impedance)", linewidth=1.5)
    ax.plot(imp_result.time, imp_result.ee_pos[:, 1], "r--", label="Y (Impedance)", linewidth=1.5)
    ax.plot(imp_result.time, imp_result.ee_pos[:, 2], "r:", label="Z (Impedance)", linewidth=1.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position (m)")
    ax.set_title("Impedance Control: End-Effector Position")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(ncol=3)
    fig.suptitle("End-Effector Position Trajectory Comparison", fontsize=14)
    fig.tight_layout()
    plt.show()

    # 图3：控制力矩对比
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    n_joints = min(6, pd_result.tau.shape[1])
    for i in range(n_joints):
        axes[0].plot(pd_result.time, pd_result.tau[:, i], label=f"Joint {i+1}", linewidth=1.0)
    axes[0].set_ylabel("Torque (N·m)")
    axes[0].set_title("PD Task-Space PID: Joint Torques")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(ncol=3, fontsize=8)
    n_joints_imp = min(6, imp_result.tau.shape[1])
    for i in range(n_joints_imp):
        axes[1].plot(imp_result.time, imp_result.tau[:, i], label=f"Joint {i+1}", linewidth=1.0)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Torque (N·m)")
    axes[1].set_title(f"{imp_result.name}: Joint Torques")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(ncol=3, fontsize=8)
    fig.suptitle("Control Torque Comparison", fontsize=14)
    fig.tight_layout()
    plt.show()


def print_summary_table(pd_result: ControlResult, imp_result: ControlResult) -> None:
    """打印对比指标汇总表（不保存文件）。"""

    def g(m: Dict[str, float], key: str) -> str:
        return f"{m.get(key, 0):.6f}"

    pd_m = pd_result.metrics
    imp_m = imp_result.metrics
    pd_m["PD_settle_time"] = pd_result.settle_time
    imp_m["IMP_settle_time"] = imp_result.settle_time

    rows = [
        ["Metric", "PD Task-Space PID", imp_result.name],
        ["Mean Position Error (m)", g(pd_m, "PD_mean_pos_err_m"), g(imp_m, "IMP_mean_pos_err_m")],
        ["Max Position Error (m)", g(pd_m, "PD_max_pos_err_m"), g(imp_m, "IMP_max_pos_err_m")],
        ["Final Position Error (m)", g(pd_m, "PD_final_pos_err_m"), g(imp_m, "IMP_final_pos_err_m")],
        ["Steady-State Error (m)", g(pd_m, "PD_steady_pos_err_m"), g(imp_m, "IMP_steady_pos_err_m")],
        ["Mean Torque (N·m)", g(pd_m, "PD_mean_torque_Nm"), g(imp_m, "IMP_mean_torque_Nm")],
        ["Max Torque (N·m)", g(pd_m, "PD_max_torque_Nm"), g(imp_m, "IMP_max_torque_Nm")],
        ["Settle Time (s)", g(pd_m, "PD_settle_time"), g(imp_m, "IMP_settle_time")],
    ]

    col_widths = [max(len(r[i]) for r in rows) + 2 for i in range(3)]
    sep = "-" * (sum(col_widths) + 4)
    print("\n" + sep)
    print(f"{'Metric':<{col_widths[0]}}  {'PD':<{col_widths[1]}}  {'Impedance':<{col_widths[2]}}")
    print(sep)
    for r in rows[1:]:
        print(f"{r[0]:<{col_widths[0]}}  {r[1]:<{col_widths[1]}}  {r[2]:<{col_widths[2]}}")
    print(sep + "\n")

    print("控制方式差异：")
    print("1. PD 位置控制：基于运动学逆解 + 动力学前馈，刚度高、跟踪精度好")
    print("2. 阻抗控制：通过调节 K_d/B_d/M_d 实现可控柔顺性，刚度可调")
    print("注：PD 基于 PUMA560，阻抗基于 MuJoCo 6DoF 臂，数值对比关注趋势而非绝对值。")


# ========================================================================
#  主函数
# ========================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PD 位置控制 vs 阻抗控制对比实验")
    parser.add_argument("--duration", type=float, default=5.0, help="仿真时长 (s)")
    parser.add_argument("--dt", type=float, default=0.002, help="仿真步长 (s)")
    parser.add_argument("--offset", type=float, default=0.06, help="末端位置偏移量 (m)")
    parser.add_argument("--pd-kp", type=float, default=0.8, help="PD Kp")
    parser.add_argument("--pd-ki", type=float, default=0.01, help="PD Ki")
    parser.add_argument("--pd-kd", type=float, default=0.15, help="PD Kd")
    parser.add_argument("--imp-preset", type=str, default="medium",
                        choices=["soft", "medium", "stiff"], help="阻抗参数预设")
    parser.add_argument("--model", type=str, default="./mujoco_xml/scene_torque.xml",
                        help="MuJoCo XML 模型路径")
    parser.add_argument("--skip-impedance", action="store_true", help="仅运行 PD 控制")
    parser.add_argument("--skip-pd", action="store_true", help="仅运行阻抗控制")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    pd_result: Optional[ControlResult] = None
    imp_result: Optional[ControlResult] = None

    if not args.skip_pd:
        print("=" * 60)
        print("正在运行 PD 位置控制（任务空间 PID + PUMA560）...")
        print("=" * 60)
        import roboticstoolbox as rtb
        puma = rtb.models.DH.Puma560()
        init_pos = puma.fkine(np.zeros(6)).t
        target_pos_pd = init_pos + np.array([args.offset, args.offset * 0.5, -args.offset * 0.4])
        print(f"  PUMA560 初始末端位置：({init_pos[0]:.4f}, {init_pos[1]:.4f}, {init_pos[2]:.4f})")
        print(f"  期望末端位置：({target_pos_pd[0]:.4f}, {target_pos_pd[1]:.4f}, {target_pos_pd[2]:.4f})")
        pd_result = run_pd_task_space_pid(
            target_pos=target_pos_pd, sim_time=args.duration, dt=args.dt,
            Kp=args.pd_kp, Ki=args.pd_ki, Kd=args.pd_kd,
        )
        print(f"  PD 控制完成：最终误差={pd_result.error_norm[-1]:.6f} m, "
              f"收敛时间={pd_result.settle_time:.3f} s")

    if not args.skip_impedance:
        print("\n" + "=" * 60)
        print(f"正在运行阻抗控制（MuJoCo + {args.imp_preset} 预设参数）...")
        print("=" * 60)
        try:
            from pathlib import Path
            sys.path.insert(0, str(Path(__file__).parent))
            from ImpedanceController import MujocoArmSim, build_presets
            dummy_preset = build_presets()["medium"]
            sim = MujocoArmSim(model_path=args.model, preset=dummy_preset, timestep=args.dt)
            init_pos_imp, init_quat_imp = sim.get_ee_pose()
            target_pos_imp = init_pos_imp + np.array([args.offset, args.offset * 0.5, -args.offset * 0.4])
            target_pose_imp = np.hstack([target_pos_imp, init_quat_imp])
            print(f"  MuJoCo 初始末端位置：({init_pos_imp[0]:.4f}, {init_pos_imp[1]:.4f}, {init_pos_imp[2]:.4f})")
            print(f"  期望末端位置：({target_pos_imp[0]:.4f}, {target_pos_imp[1]:.4f}, {target_pos_imp[2]:.4f})")
            imp_result = run_impedance_experiment(
                target_pose_7dof=target_pose_imp, sim_time=args.duration, dt=args.dt,
                model_path=args.model, preset_name=args.imp_preset,
            )
            print(f"  阻抗控制完成：最终误差={imp_result.error_norm[-1]:.6f} m, "
                  f"收敛时间={imp_result.settle_time:.3f} s")
        except Exception as e:
            print(f"  阻抗控制运行失败：{e}")

    if pd_result is not None and imp_result is not None:
        plot_comparison(pd_result, imp_result)
        print_summary_table(pd_result, imp_result)
    elif pd_result is not None:
        print("\n仅运行了 PD 控制，跳过对比分析。")
    elif imp_result is not None:
        print("\n仅运行了阻抗控制，跳过对比分析。")

    print("对比实验完成！")


if __name__ == "__main__":
    main()
