# eth_mpc_gate：ETH V3 门控混合轨迹跟踪功能包

本 ROS 2 Jazzy 功能包将 `ETH MPC Guard V3` 门控融合算法集成到 `/home/orin24/RLcar` 实车控制栈中，并在**运行时支持切换基础控制器**（`mpc`、`pure_pursuit`/`pp`、`pid`），由 V3 循环门控自动平衡基础控制器与 ETH 的前轮转向输出。

车端推理已将 `policy.pt` 导出为纯 NumPy FP32 权重（`models/v3_strong/fusion_fp32.npz`，带 SHA-256 校验），**不依赖 PyTorch 或 GPU**，每步 50 ms 控制周期内即可完成推理。

> **安全与标定边界**：本包默认禁用运动输出（`output_enabled:=false`）、不打开串口（`start_serial_bridge:=false`、`serial_dry_run:=true`），实车安全监督启动时锁存软件急停。轴距 `0.51 m`、转向映射比例、固定油门 `0.15` 对应车速及停车距离仍属未标定参数；当使用 `pure_pursuit` 或 `pid` 替换原训练期的线性 `mpc` 作为门控基础分支时，实车闭环效果仍需独立验证。

## 1. 算法与可切换基础控制器

每 50 ms 控制周期内，ETH 与所选基础控制器读取**同一帧延迟后的物理观测**，输出统一为**前轮物理转角（度，左转为正）**，随后经 V3 门控融合：

```text
ρ = α² / (α² + τ²),   τ = 0.30
δ_ETH  = (1 − ρ) · δ_V1_ETH + ρ · δ_V2_ETH
δ_out  = (1 − α) · δ_ETH    + α · δ_BASE
```

其中 `base_controller` 可在运行时选择：

| `base_controller` | 说明 | 默认参数来源 |
| --- | --- | --- |
| `mpc`（默认） | V3 原生 48 步线性 MPC 首步增益（分 0.45 / 0.75 m/s 两档），与原 `network.ts` 数值对齐 | `fusion_fp32.npz` 内置 `mpc` 矩阵 |
| `pure_pursuit`（别名 `pp`） | 几何纯跟踪（`wheelbase=0.51`, `lookahead=clamp(0.8+1.0*|v|, 0.8, 1.6)`） | `pure_pursuit_lane_change.yaml` |
| `pid` | 双误差预瞄横向 PID（`preview=0.5 m`, `kp_preview=20.0`, `kp_yaw=0.5`） | `pid_tracking.yaml` |

同时支持通过 `gate_mode` 在运行时切换融合模式：
- `mix`（默认）：由 V3 GRU 门控自动输出 `α ∈ (0, 1)` 平衡基础控制器与 ETH；
- `base`（或 `mpc`）：固定 `α = 1.0`（纯所选基础控制器）；
- `eth`：固定 `α = 0.0`（纯 ETH）；
- `half`：固定 `α = 0.5`。

## 2. 构建与离线自检

```bash
cd /home/orin24/RLcar
source ./setup_env.sh
colcon build --symlink-install --packages-select eth_mpc_gate
source ./setup_env.sh

# 离线 SHA-256 校验 + TorchScript 数值对齐复验 + 理想运动学多基础控制器验证（无需 ROS/硬件）
ros2 run eth_mpc_gate replay --path 4s.yaml --base mpc pure_pursuit pid
```

## 3. 预览运行（无硬件输出、不打开串口）

```bash
# 默认：base_controller:=mpc, gate_mode:=mix, output_enabled:=false
ros2 launch eth_mpc_gate eth_mpc_gate.launch.py \
  path_file:=4s.yaml base_controller:=mpc gate_mode:=mix \
  near_zero_delay:=4,8,4,8 record_experiment:=false

# 运行时切换为纯跟踪作为基础控制器
ros2 launch eth_mpc_gate eth_mpc_gate.launch.py \
  path_file:=1lane.yaml base_controller:=pure_pursuit gate_mode:=mix \
  pp_lookahead_base:=0.8 near_zero_delay:=4,8,4,8 record_experiment:=false

# 运行时切换为 PID 作为基础控制器
ros2 launch eth_mpc_gate eth_mpc_gate.launch.py \
  path_file:=4s.yaml base_controller:=pid gate_mode:=mix \
  record_experiment:=false

# 只读影子模式（仅监听动捕和 ADC，不创建任何控制指令发布者）
ros2 run eth_mpc_gate shadow --ros-args \
  -p path_file:=4s.yaml -p base_controller:=pure_pursuit
```

状态话题：`/eth_mpc_gate/status`（JSON，包含 `base_controller`、`gate_mode`、`alpha`、`gate_alpha_raw`、`eth_update_fraction`、`base_deg`、`mpc_deg`、`eth_deg`、`fused_deg`、`physical_target_deg`、`live_ey_m`、`reason` 等）。

## 4. 实车闭环启动示例（仅供现场硬件确认后使用）

启动前必须先确认 `/dev/ttyTHS1` 无其他进程占用、硬件急停可用、转向符号和动捕刚体正确：

```bash
# 例：使用纯跟踪作为门控基础控制器运行 1lane.yaml，4~8 步观测与转向延迟
ros2 launch eth_mpc_gate eth_mpc_gate.launch.py \
  path_file:=1lane.yaml base_controller:=pure_pursuit gate_mode:=mix \
  model_speed_mps:=0.45 near_zero_delay:=4,8,4,8 \
  start_state_receive:=true start_serial_bridge:=true serial_dry_run:=false \
  output_enabled:=true manual_hardware_estop_ack:=true \
  fixed_throttle:=0.15 record_experiment:=true
```

复位软件急停与使能流程与现有 RLcar 栈一致（需分步确认 `/tracking/safety_status` 与 `/eth_mpc_gate/status`）：
1. `ros2 service call /trajectory_tracking/emergency_stop std_srvs/srv/SetBool "{data: false}"`
2. 确认 `reason == "ready_to_enable"` 且安全监督 `ready == true`
3. `ros2 service call /trajectory_tracking/enable std_srvs/srv/SetBool "{data: true}"`
