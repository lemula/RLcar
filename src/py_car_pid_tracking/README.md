# py_car_pid_tracking

将 `D:\Database\py_car` 的预瞄横向 PID 移植到真实小车 ROS 2 系统。算法只控制转向；纵向使用用户指定的固定油门 **0.15**，不启动速度 PID。

## 控制契约

标准入口使用后轴 `/vehicle/local_odometry`、`/vehicle/localization_valid_local` 和 `/vehicle/local_origin`，路径随局部坐标会话绑定；独立 world profile 保持世界输入。

车辆状态定义为两维，按以下顺序发布到 `/pid_tracking/state`：

```text
[横向预瞄误差 e_preview（m）, 航向角误差 e_heading（rad）]

preview_x = x + Lp*cos(yaw)
preview_y = y + Lp*sin(yaw)
e_preview = -(preview_x-ref_x)*sin(ref_yaw)
            +(preview_y-ref_y)*cos(ref_yaw)
e_heading = wrap_to_pi(yaw-ref_yaw)
```

预瞄点相对于匹配线段左侧为正；航向误差为车辆航向减参考切线航向。低速首版假设侧偏角 beta=0，不将噪声敏感的速度方向作为额外反馈输入。

源项目的两路 PID 及未饱和时积分更新逻辑保留：

```text
steering_deg = clip(-(PID_heading(e_heading_deg) + PID_preview(e_preview))
                    + curvature_feedforward)
```

ROS 节点在边界将航向 rad 转 deg、PID 软件转角 deg 转 rad；再按既有 `steering_sign=-1` 适配执行侧符号。软件转角与真实前轮角的映射尚待静态确认；`steering_physical_rad` 是遗留名称，不能将其当作 ADC 测量。实际转角反馈仍是单独的 `/vehicle/steering_angle`，不将命令冒充测量。

源默认曲率前馈系数是 0.6，本包默认 **0.0**，即只使用上述双误差反馈。`motion_gate_speed_mps` 仅用于复用既有安全监督与固定油门的运行/停止门控；它不构成实际车速目标或速度闭环。固定油门不保证恒速。

## 相比 CarSim 的必要适配

- 不加载 CarSim DLL、仿真后端、模拟时延或 RL 权重。
- 内部位置 m、ROS 转角 rad、时刻 s，不复用原工程的 km/h 数值。
- 标准 YAML 预瞄距离 0.3 m；不继承 CarSim 构造函数的 4 m 最小值。
- 标准 YAML 采用待验证候选 kp_preview=30、kp_yaw=0.8、I/D=0、软件转角限幅 10°；轴距与命令符号沿用当前纯跟踪配置。
- 路径匹配保留原线段投影算法，搜索窗口和航向评分权重按小车尺度配置；默认权重 0.5 m/rad，不把原 6.0 当作标定结果。
- 控制周期名义上为 0.05 s；PID 使用实际控制间隔，间隔异常时停止并重置。
- 默认预览模式仍计算和发布误差/物理转角诊断，但候选控制和运行门控均为零，controller_valid=false。
- 禁用时冻结积分并跟踪误差历史；状态无效、停止或路径重载时重置 PID。预瞄点到达末端不会被当作后轴到达终点。
- 后轴越过末端切线平面但未进入目标半径时，以 `path_end_passed` 故障退出，避免固定油门持续驶离终点。

源文件和交接文档 SHA-256 见 `docs/source_manifest.json`。原项目的 `tests/test_realcar_tracking.py` 引用了缺失后端，本次不将它计为通过；本包提供独立的适配测试。

## 构建与预览

```bash
cd /home/orin24/RLcar
source ./setup_env.sh
colcon build --symlink-install --packages-up-to py_car_pid_tracking
source ./setup_env.sh
ros2 launch py_car_pid_tracking pid_tracking.launch.py \
  path_file:=/home/orin24/RLcar/data/recorded_path.yaml
```

当前源码树缺少默认示例路径；必须显式传入存在且坐标正确的 `path_file`。可用录制器采集实际路线，局部模式应录制局部路径。

默认 `output_enabled=false`、串口不启动、安全监督 disabled。该入口会启动接收节点、PID、安全监督和固定油门节点，不启动 Pure Pursuit 或速度 PID；不要与另一套跟踪/接收启动入口并行运行。

开启 RViz 预览可添加 `start_rviz:=true`。诊断话题还包括 `/pid_tracking/preview_error`、`/pid_tracking/heading_error`、`/pid_tracking/steering_physical_rad`、`/pid_tracking/status`。

## 参数

- PID 与固定油门：`src/py_car_pid_tracking/config/pid_tracking.yaml`。
- 定位：`src/state_receive/config/state_receive.yaml`。
- 既有安全与串口参数：`src/truck_path_tracking/config/tracking.yaml`。

启动参数 `params_file`、`state_params_file`、`actuation_params_file` 可替换相应配置。`path_file`、`preview_distance`、`fixed_throttle`、`output_enabled` 仅在显式传入时覆盖 YAML；动捕 IP/刚体选择同样只在显式指定时覆盖。

固定油门在本包配置中是 0.15，仍受既有 max_throttle 限制。终点、控制器无效、定位失效、超时或安全禁用时，油门回到零；不以“固定油门”为由绕过这些门控。

`/pid_tracking/reload_path`（std_srvs/Trigger）在安全监督禁用后重新读取当前路径文件并复位。不会在移动中热切换路径。

## 后续实车操作

本次仅部署和离线验证。硬件阶段需确认实际路径、转角符号、预瞄/增益、后轴几何、急停及停止余量。准备输出时需显式 `output_enabled:=true`；真实串口另需 `start_serial_bridge:=true serial_dry_run:=false`；跟踪仍需显式使能 `/trajectory_tracking/enable`。这些动作未由本次任务执行。

## 验证

```bash
ROS_DOMAIN_ID=217 colcon test --packages-select state_receive truck_path_tracking py_car_pid_tracking
colcon test-result --verbose
```

软件验证、数值仿真与实车结果分别报告。PID 增益、0.3 m 预瞄和 0.15 固定油门都是待 PID 实车确认的初值，不能将源码移植或离线测试通过表述为实车跟踪成功。


## 默认局部轨迹与会话检查（2026-10-28）

标准 pid_tracking.launch.py 默认 YAML 现在开启 use_local_coordinates，
订阅 `/vehicle/local_odometry`、`/vehicle/localization_valid_local` 和
`/vehicle/local_origin`。标准 YAML 已指定现有 lane_change_local.yaml；类默认在 path_file 为空时仍会寻找缺失的 example_path_local.yaml，裸运行时请显式指定路径。逻辑
frame_id=tracking_local。世界模式也须显式指定 `mocap_world` 路径；裸运行不加载 YAML 的类默认仍兼容原世界模式。

原点到达前不控制。加载原点后，实际参考路径和状态 frame 均绑定到
tracking_local__<session_id>。若新会话状态先于原点信息到达，会因 frame
不匹配而失效；原点变化也会锁止输出。停车、禁用安全使能后调用现有
`/pid_tracking/reload_path` 才可接受新原点，并清空 PID、匹配索引、目标
锁存和接收缓存，等待新状态与有效性心跳。旧时延缓存的 frame 或早于
新原点的时间戳不会被接收。

局部路径分两种：

- 手工生成的模板：frame_id=tracking_local、不含 local_origin，随本次
  起点和车头方向放置。不能仅将真实世界路线改名冒充模板。
- record_local_path.launch.py 录制的路线：保存 local_origin 及实际会话
  frame。重新启动后按“旧局部 -> 动捕世界 -> 新局部”重投影，保持物理
  路线；要求动捕世界仍是同一标定坐标系。世界坐标不同会拒绝。

沿用世界坐标路径时，选择独立保留的 profile：

```bash
ros2 launch py_car_pid_tracking pid_tracking.launch.py \
  params_file:=/home/orin24/RLcar/src/py_car_pid_tracking/config/pid_tracking_world.yaml \
  path_file:=/absolute/path/world_path.yaml
```

普通启动仍为 output_enabled=false，串口关闭，安全监督未使能，固定油门
设置仍为 0.15。添加坐标系不会使能运动。已有独立接收节点时，PID 启动
应设置 start_state_receive:=false，避免双发布。


## 首轮 PID 配置（2026-11-04）

根据 tj1 Pure Pursuit 记录，当前符号调整后执行指令到已标定前轮反馈的动态增益约 1.8，尚未进行输出映射静态校准。首轮候选参数因此使用 kp_preview=30.0（命令度/m）、kp_yaw=0.8（命令度/航向度）、preview_distance=0.3 m，I/D 与额外前馈均为 0；20 Hz 控制、固定油门 0.15。保持现有执行映射，不把 70/2 直接搬到实车。限幅在 PID、安全监督与串口三层同时设为软件命令 ±10°，并非实测前轮 ±10°。max_preview_error=0.3 m 与后轴横向偏差不是同一个量。

pid_tracking.yaml 现在同时包含完整 safety/fixed_throttle/serial 覆盖，按当前纯跟踪实车入口保留真实转角反馈、STM32 连接、adc-4 固件、定位和 1.0 m/s 实测速度门控，以及 0.25 s 指令超时。通用 actuation_params_file 先读，PID YAML 后读；不要在自定义 PID YAML 时丢弃这些门控。标准 YAML 路径为 lane_change_local.yaml，无人工时延；默认 output_enabled=false、串口关闭、软件急停锁存且跟踪禁用。

零输出预览：

```bash
cd /home/orin24/RLcar
source ./setup_env.sh
ros2 launch py_car_pid_tracking pid_tracking.launch.py
```

已有独立 state_receive 时加 `start_state_receive:=false`；禁止与 Pure Pursuit 控制、安全监督、油门或串口节点并行。纯跟踪和本 PID 标准配置都保持外部急停心跳要求。

现场无可读硬件急停状态时，专用操作模式需要显式传入 `software_estop_test_mode:=true manual_hardware_estop_ack:=true`；仅在人员能够操作独立硬件急停且场地清空时使用。该模式只在 launch 层取消缺失的外部急停话题要求，启动仍禁用且软件急停锁存；定位、真实转角反馈、连接、固件和速度门控继续保留。缺少 acknowledgement 会在启动前拒绝。PID 时延组合也转发这两个参数；首轮请使用上面的无时延 PID 入口。

自动 CSV、轨迹/误差图片和停止原因记录默认开启，保存到 `/home/orin24/RLcar/results/独立目录/`。PID 路径重载服务是 `/pid_tracking/reload_path`（Trigger），应在停止、禁用后使用。上述候选只经过离线回放和隔离 ROS 验证，未完成 PID 实车整定；执行映射修正为一比一后需重新选择增益及限幅，不能继续叠加旧增益补偿。


## Localization last-true timeout (2026-11-10)

Safety, Pure Pursuit and PID now require a true localization flag within `localization_valid_timeout: 0.25` seconds. False messages do not refresh the deadline or immediately discard an otherwise valid pose. Startup still requires a true; expiry stops, and recovery never automatically enables safety. Odometry validity/freshness, command, feedback, firmware, connection and emergency gates remain independent. See `/home/orin24/RLcar/LOCALIZATION_TRUE_TIMEOUT_20261110.md`.
