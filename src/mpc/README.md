# mpc：面向 RLcar 实车的带转向滞后与速率约束 LTV-MPC 功能包

本 ROS 2 Jazzy 功能包在 `/home/orin24/RLcar/src/mpc` 实现一套**在线求解的约束线性时变运动学自行车 + 一阶转向执行滞后 MPC**，用于替代原 `eth_mpc_gate` 中基于 AGX 离线拟合的线性 MPC 增益。

## 1. 相比原 AGX 线性 MPC 的核心改进

根据实车 `results/pp/pp0000_1217` 与 `results/gatepp0000` 日志观测（固定油门 `0.15` 下均速约 `0.47 m/s`、转向指令-实测轮角近似 `1:1`、有效轴距 `L_eff ≈ 0.48~0.51 m`、舵机一阶滞后 `τ ≈ 0.22 s`、安全监督转向速率上限 `0.40 rad/s`），原 AGX MPC 效果差的主要原因是模型失配且未考虑 `0.22 s` 舵机滞后和 `0.40 rad/s` 监督层限速。本包针对性改进如下：

1. **实车物理预测模型**：3 状态 LTV 模型 `[ey, epsi, delta_wheel]`，显式包含一阶转向滞后 `actuator_tau_s`（默认 `0.20 s`，由实测 ADC `/vehicle/steering_angle` 初始化）及全预测时域（`N=25` 步 = `1.25 s`）的参考曲率前馈 `delta_ref = atan(L * kappa)`。
2. **全时域硬约束在线 QP 求解**：采用纯 NumPy + SciPy Cholesky 热启动 ADMM 求解器，在预测时域每一步显式约束转角幅值（`±20°`）与转角变化率（`±0.40 rad/s`，与 `tracking_safety_supervisor` 保持一致），提前入弯以抵消舵机滞后和限速相位延迟。
3. **低算力、无外部求解器依赖**：仅依赖系统已安装的 `python3-numpy` / `python3-scipy`，在 Jetson 上单步求解时间约 `< 1 ms`（远小于 50 ms 控制周期）。
4. **完整接入 RLcar 安全与时延体系**：支持 `near_zero_delay:=ho1,ho2,hi1,hi2`、可选里程计延迟前推补偿 `delay_compensation_mode:=odom_age`、`tracking_experiment` 自动记录，以及 `/trajectory_tracking/emergency_stop` + `/trajectory_tracking/enable` 安全门控。

> **标定与验证边界**：`wheelbase=0.51 m`、`actuator_tau_s=0.20 s` 及代价权重均为基于历史日志的初始候选值，未在本包构建阶段进行实车闭环驾驶；实车运行前仍需核对 `/dev/ttyTHS1` 独占、硬件急停、动捕刚体与刹车距离。

## 2. 构建与离线仿真测试

```bash
cd /home/orin24/RLcar
source ./setup_env.sh
colcon build --symlink-install --packages-select mpc
source ./setup_env.sh

# 离线仿真（模拟 0.22 s 舵机滞后 + 0.40 rad/s 监督限速）
ros2 run mpc simulate --all-paths --delay 0,0,0,0
ros2 run mpc simulate --paths 4s.yaml 1lane.yaml --delay 4,8,4,8
```

## 3. 运行方式

- **无硬件预览（默认禁用输出、不打开串口）**：
  ```bash
  ros2 launch mpc mpc.launch.py path_file:=4s.yaml near_zero_delay:=0,0,0,0 record_experiment:=false
  ```
- **只读影子观测**：
  ```bash
  ros2 run mpc shadow --ros-args -p path_file:=4s.yaml
  ```
- **实车闭环**（启动后同样按 `/trajectory_tracking/emergency_stop` 复位 → 检查 `/mpc/status` 与 `/tracking/safety_status` → `/trajectory_tracking/enable` 使能流程执行）：
  ```bash
  ros2 launch mpc mpc.launch.py \
    path_file:=4s.yaml near_zero_delay:=0,0,0,0 \
    start_state_receive:=true start_serial_bridge:=true serial_dry_run:=false \
    output_enabled:=true manual_hardware_estop_ack:=true \
    fixed_throttle:=0.15 record_experiment:=true
  ```

关键调参入口（均可在 launch 命令行覆盖）：`horizon`、`actuator_tau_s`、`q_ey`、`q_epsi`、`r_ddelta`、`max_steering_rate_radps`、`delay_compensation_mode`（`none` 或 `odom_age`）。
