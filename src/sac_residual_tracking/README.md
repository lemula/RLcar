# SAC 残差轨迹跟踪

本包仅支持 `history11_anchor_30k_r4` 的 **11 特征 × 24 帧** Actor。控制链支持 PID 或专用入口中的 Pure Pursuit 基础转角 → 有界残差 → 原安全监督 → 固定油门/唯一串口桥。模型推理和车控节点在同一控制链中；不在实车训练。

## 模型与输入

`models/history11_anchor_30k_r4/` 包含用户交付的原 `actor.pt` 和 `deployment_config.json`、从该权重导出的 `actor.onnx`、在本车 Orin NX 上编译的 `actor_fp32.plan`，以及两个导出校验清单。每周期输入 11 个特征，24 帧按旧到新拼接为 264 维；第 1 帧重复填充历史。特征顺序为航向误差、航向误差变化、预瞄误差、预瞄误差变化、参考曲率、上周期安全监督后的转角指令、该指令变化、上周期经约束的残差、平面速度、横摆角速度和当前 PID 基础转角。角度输入为 rad；观测模块按训练配置归一化一次。指令历史不是 ADC 实测转角。

网络输出 `tanh(mean)`，是归一化残差目标，先乘训练目标上限 20°，再由部署约束限制为 ±2°、每步变化最多 0.1°，与 PID 相加后总转角限制为 ±20°。训练时的变化/合成上限分别是每步 2.5°、±22.918°；部署更保守，实际跟踪效果未验证。训练要求 20 Hz、0.5 m 预瞄；模型加载时校验输入协议、原权重及导出文件哈希。当前 PID 参数取项目现行配置，其与源训练 PID 是否一致仍待核对。

## GPU 推理

默认 `model_backend: tensorrt`。本车安装的 TensorRT 10.16.2.10、CUDA Runtime 13.2 和项目隔离目录 `.deps/history_target/gpu` 中的 `cuda-bindings==13.2.0` 用于运行固定 `[1,264]` FP32 引擎。引擎以 `--noTF32` 构建；加载时校验原权重、ONNX、引擎哈希及 TensorRT/CUDA/设备型号。引擎不适合直接复制到另一块 GPU 或升级后的 TensorRT 环境，校验失败即保持运动输出无效。

在 Jetson 上，本引擎对 50 个输入与 CPU ONNX 的归一化动作最大差约 `3.69e-7`。100 次端到端推理平均约 `1.07 ms`、p95 约 `1.45 ms`，包含主机与 GPU 的数据复制及流同步。CPU ONNX 在同机的平均约 `0.56 ms`；此小网络的 GPU 路径并不更快，但可把 Actor 计算移出 CPU。性能数字是离线基准，不是整条 ROS 链路的最坏时延。

隔离零运动预览：

```bash
cd /home/orin24/RLcar
source ./setup_env.sh
ros2 launch sac_residual_tracking sac_tracking.launch.py \
  compensation_enabled:=true output_enabled:=false \
  start_state_receive:=false start_fixed_throttle:=false \
  start_serial_bridge:=false record_experiment:=false
```

该命令不提供车辆状态，因此只验证模型加载与零输出。需要检查现场输入时，可开启只读定位并保持 `output_enabled:=false`、`start_serial_bridge:=false`。通过 `/sac_tracking/status` 检查 `model_loaded`、`model_backend`、`engine_sha256`、`inference_s` 和故障原因。`model_backend:=onnx` 可明确选择 CPU 对照；`model_backend:=torch` 仅用于离线比较，须自行把 `.deps/history_target/python` 加入 `PYTHONPATH`，当前 CPU PyTorch 推理不满足 50 ms 期限。launch 只给 SAC 节点加入 GPU/ONNX 隔离依赖路径，不覆盖动捕节点的 protobuf 环境。

默认 `compensation_enabled=false`、`output_enabled=false`、`start_serial_bridge=false`、`serial_dry_run=true`，安全监督启动时锁定软件急停。模型缺失、校验失败、输入/指令超时、推理异常或超时都会撤销控制有效性并输出零；不会自动退回 PID 继续行驶。软件急停命令：

```bash
ros2 service call /trajectory_tracking/emergency_stop std_srvs/srv/SetBool "{data: true}"
```

本包的构建和零运动预览不代表实车闭环成功。实际执行前仍需核对动捕、位姿与速度、转向符号及反馈、行驶速度、独占串口和场地安全条件。


## Pure Pursuit observations and delayed SAC (2026-11-16)

New entry: `ros2 launch sac_residual_tracking pure_pursuit_sac_delay.launch.py`.
This entry creates one Pure Pursuit controller, one delay relay, the existing raw-state
safety supervisor, fixed throttle, receiver and an optional single serial bridge.
Do not start the original PP, PID or SAC launch alongside it.
Defaults: compensation disabled, motion output disabled, serial closed, throttle 0.15.

Pure Pursuit now publishes `/tracking/heading_error` (rad) and
`/tracking/preview_error` (m); `/tracking/cross_track_error` remains rear-axle lateral
error. Network errors use a separate fixed `error_preview_distance=0.5` m,
independent of PP's dynamic lookahead. Preview projection uses the existing PID's
left-positive lateral convention, heading = wrap(vehicle yaw - projected tangent),
curvature interpolation and duplicate-point filtering. The initial projection searches
the whole route, subsequent projections use the local search window.

The dedicated SAC node publishes `/sac_tracking/observation`: normalized 11-feature
frames, oldest to newest, 24 frames = 264 values. The feature sequence is unchanged:
heading, heading delta, preview lateral error, preview delta, reference curvature,
post-safety command, command delta, previous bounded residual, planar speed, yaw rate,
and current base command. Angles at this interface are radians. The base command
is now Pure Pursuit. Existing model dimensional compatibility does not establish
closed-loop suitability with this changed base controller.

Preview with the actual model (no motion or serial):

```bash
source /home/orin24/RLcar/setup_env.sh
ros2 launch sac_residual_tracking pure_pursuit_sac_delay.launch.py \
  delay_params_file:=/home/orin24/RLcar/src/vehicle_delay/config/delay_1_2.yaml \
  compensation_enabled:=true output_enabled:=false \
  start_serial_bridge:=false record_experiment:=false
```

Inspect `/sac_tracking/status`, `/sac_tracking/observation`, `/tracking/heading_error`,
`/tracking/preview_error` and `/delay/status`. Model absence, nonfinite inference,
inference timeout, invalid state and stale command inhibit motion. Fault, goal,
safety transitions and path/session replacement clear residual history. Dedicated
recorder remaps both error inputs to the PP topics. State delay expands only
`max_pose_age`, retaining original pose receive and safety-heartbeat deadlines.

Residual defaults remain +/-2 degrees and 0.1 degree per step, total steering at
most the serial bridge limit (currently 20 degrees). Default model is
history11_anchor_30k_r4 with TensorRT. No real-car validation or calibration is
claimed by software tests.

The recorder deliberately masks preview_error_m while safety is disabled; use
/tracking/preview_error to inspect preview values without enabling motion.


## Four-value delay argument (2026-11-17)

The delay order follows py_car: `ho1,ho2,hi1,hi2` = state lower/upper,
control lower/upper, in sample steps. At 0.05 s per step, `8,9,8,9` means
0.40-0.45 s per channel. The name near-zero-delay does not imply a small delay.

Exact py_car-style CLI, model preview with serial closed:

```bash
source /home/orin24/RLcar/setup_env.sh
ros2 run sac_residual_tracking pure_pursuit_sac_test \
  --near-zero-delay 8,9,8,9 \
  compensation_enabled:=true output_enabled:=false \
  start_serial_bridge:=false record_experiment:=false
```

Equivalent ROS launch syntax:

```bash
ros2 launch sac_residual_tracking pure_pursuit_sac_delay.launch.py \
  near_zero_delay:=8,9,8,9 compensation_enabled:=true
```

`vehicle_delay` delay.launch.py, pid_tracking_delay.launch.py and
pure_pursuit_delay.launch.py also accept `near_zero_delay:=8,9,8,9`.
If omitted, the existing YAML bounds are used. If supplied, only four bounds
are overridden; period, wiring, seeds and safety budgets stay as configured.
A resolved `/tmp/rlcar_delay_*.yaml` snapshot feeds the relay, controller age
budget and recorder, so the experiment saves effective bounds rather than
only the original profile. Keep snapshots for experiment provenance.
Invalid tuple length, nonintegers, negative/reversed bounds, or upper bounds
above 2000 are rejected before controller startup.
