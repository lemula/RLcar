# RLcar：LuMo 动捕定位与车辆轨迹跟踪

工作区：`/home/orin24/RLcar`。从本机 `/home/orin24/truck_ws/src/truck_path_tracking` 迁移，原工作区保留；接收代码已整理为 `src/state_receive` ROS 2 功能包。


## 当前包结构与独立接收入口

```text
src/
  state_receive/          动捕接收、状态转换、SDK、配置和独立启动文件
  truck_path_tracking/    轨迹录制、Pure Pursuit、速度控制、安全监督和串口桥
```

定位配置：`src/state_receive/config/state_receive.yaml`。
跟踪/执行配置：`src/truck_path_tracking/config/tracking.yaml`。
定位默认值继承上述接收配置；跟踪启动参数 `state_params_file` 可指定其他接收配置。
兼容旧 `params_file` 中的接收节点参数；显式 CLI 覆盖优先。

只启动接收功能：

```bash
cd /home/orin24/RLcar
source ./setup_env.sh
ros2 launch state_receive state_receive.launch.py
```

此入口不启动轨迹控制或串口。不要再同时启动另一套接收节点。
原始根目录 SDK 已备份，运行不依赖旧目录或 `sdk_directory` 参数。

## 数据链

```text
state_receive ROS 包（包内 SDK，ZeroMQ + protobuf，只订阅）
 -> mocap_pose_adapter
 -> /vehicle/odometry、/vehicle/estimated_speed、/vehicle/localization_valid
 -> Pure Pursuit + 安全监督 + 独立速度控制
 -> STM32 串口桥（默认不启动，dry_run 默认 true）
```

新启动链无需安装、查找或启动 FAST-LIO、RoboSense 和 LiDAR pose adapter。保留传统跟踪作为基线，本次未实现 RL 策略训练或推理。

## 状态约定

- 用户确认输入位置单位 mm，Z 朝上、X 朝前；接收端转换为 m。
- 刚体原点按用户说明对应之前的雷达原点，复用原配置 `lidar_to_rear_x=-0.7 m`，即 `rear_axle_in_rigid_m: [-0.7, 0.0, 0.0]`。不叠加原 IMU 到雷达的偏移。
- 该偏移、轴距、转角符号、PID 和执行器限制仍是沿用值，尚未在本次工作中实测。
- 世界坐标使用 `mocap_world`，跟踪参考点为 `rear_axle`。实际转角反馈和命令转角保持分开，ROS 使用 rad、STM32 JSON 使用 deg。
- 新速度来自后轴中心位置的 0.15 s 短窗口线性拟合并投影到车体方向。速度有符号；启动和恢复阶段先等待窗口就绪。滤波延迟/精度需实测，不将 SDK 未说明单位的速度直接接入油门闭环。
- SDK 的时间戳单位和时钟基准尚未知，默认 Odometry 使用本机接收时间。保留原始时间戳诊断，并拒绝不增长的时间戳/帧号；这不能证明绝对感知延迟已受控。确认同步 Unix 时间后才设置 `source_timestamp_scale` 和 `source_timestamp_is_unix`。
- 状态协方差尚未标定，不应作为已标定估计器输入。

## 依赖、构建和测试

系统：Ubuntu 24.04、ROS 2 Jazzy。ZeroMQ/protobuf 安装在 `.python_deps`，不修改系统 Python。SDK 由旧版 protoc 生成，私有依赖固定为 protobuf 3.20.3 和 pyzmq 26.4.0。

```bash
cd /home/orin24/RLcar
source ./setup_env.sh
colcon build --symlink-install --packages-up-to truck_path_tracking
source ./setup_env.sh
ROS_DOMAIN_ID=217 colcon test --packages-select state_receive truck_path_tracking
colcon test-result --verbose
```

必要时重装工作区私有依赖：

```bash
cd /home/orin24/RLcar
python3 .tools/pip.pyz install --only-binary=:all: \
  --target .python_deps -r requirements-runtime.txt
```

不要同时 source 旧工作区后启动旧的控制节点。`ros2 pkg prefix truck_path_tracking` 应指向 `/home/orin24/RLcar/install/truck_path_tracking`。

## 只接收定位，不输出车辆控制

当前配置的服务端为 `192.168.2.5:6868`。接收节点不调用 SDK 的广播配置、广播启停、录制或评估接口；服务端需已经开始广播刚体数据。原始 SDK 和示例已备份至 `.migration/state_receive_package_20261021_98eb/original_state_receive`。

```bash
cd /home/orin24/RLcar
source ./setup_env.sh
ros2 launch truck_path_tracking tracking.launch.py \
  start_tracking:=false start_longitudinal:=false \
  start_serial_bridge:=false
```

若帧内只有一个刚体，自动锁定其 ID，此后不切换到其他刚体。若多个刚体则拒绝自动选择；使用以下参数指定，避免误认其他物体：

```bash
ros2 launch truck_path_tracking tracking.launch.py \
  start_tracking:=false start_longitudinal:=false \
  start_serial_bridge:=false rigid_body_id:=7
```

`7` 只是示例；实际 ID/名称可查看 `/mocap/status` 的 rigid_bodies 字段。也可使用 `rigid_body_name:=实际名称`。服务器重启导致帧号/源时间戳回退时，接收端保持无效，确认后重启接收节点重新建立会话。

诊断话题：`/mocap/status`、`/mocap/rigid_body_pose`、`/vehicle/odometry`、`/vehicle/estimated_speed`、`/vehicle/localization_valid`。刚体原始 pose 的原点仍是车头标记；车辆 odometry 已换算到后轴中心。

## 录制新路径和跟踪预览

旧路径属于 FAST-LIO 的 `camera_init` 世界坐标，不能仅改 frame_id 就当作新动捕路径。原路径仍在原工作区，新工作区仅提供明确标记的 mocap 示例，实际行驶前需重新录制或完成坐标变换并验证。

```bash
ros2 launch truck_path_tracking tracking.launch.py \
  start_tracking:=false start_longitudinal:=false \
  start_recorder:=true start_serial_bridge:=false
```

使用 `/trajectory_recorder/record` 服务开始/停止记录；输出默认位于 `data/recorded_path.yaml`。录制期间如何移动小车属于独立的人工操作。

新路径准备好后，可启动跟踪计算与 RViz 预览：

```bash
ros2 launch truck_path_tracking tracking_light_rviz.launch.py \
  path_file:=/home/orin24/RLcar/data/recorded_path.yaml \
  start_serial_bridge:=false
```

安全监督默认 disabled，预览命令不连接执行器。若需要查看串口编码结果，另外明确指定 `start_serial_bridge:=true serial_dry_run:=true`；此模式不打开串口。

## 后续实车操作的边界

此段记录最初迁移时的验证边界；后续现场测试和当前配置见工作区根 README。实车前核实刚体选择、左右转角符号、后轴偏移、有效状态、停止距离、急停和串口唯一占用。实际串口要求显式 `start_serial_bridge:=true serial_dry_run:=false`，跟踪还需显式调用 `/trajectory_tracking/enable`。

状态丢失/冻结、定位有效性失效、候选命令或有效性心跳超时均会拒绝使能或退出，并输出零目标速度；零油门不代表主动制动。定位恢复不会自动重新使能。

## 验证记录

本机生成的 protobuf/ZeroMQ 数据只用于验证接口、转换和故障处理；不得将其称为真实动捕精度验证或实车跟踪成功。本次包拆分的构建、测试和冒烟记录见 `.migration/STATE_RECEIVE_PACKAGE.md`；此前迁移记录保留为历史报告。


## 录制局部路径（2026-10-28）

先启动一次 state_receive，使 `/vehicle/local_origin` 和局部里程计可用，
再运行仅录制的入口（不启动接收、跟踪、油门或串口）：

```bash
ros2 launch truck_path_tracking record_local_path.launch.py
```

该入口配置 odom_topic=/vehicle/local_odometry、逻辑 frame_id=tracking_local、
local_origin_topic=/vehicle/local_origin，默认输出
`/home/orin24/RLcar/data/recorded_local_path.yaml`。开始时等待原点，不默认录制。

```bash
ros2 service call /trajectory_recorder/record std_srvs/srv/SetBool "{data: true}"
# 完成记录后停止并保存：
ros2 service call /trajectory_recorder/record std_srvs/srv/SetBool "{data: false}"
```

这两条服务只控制录制。路径文件保存实际 session frame 和 local_origin，
供 PID 在新会话中保留世界物理路线；frame 不符或记录中原点变化会使本次
记录无效并拒绝保存。原世界坐标录制可保持 local_origin_topic 为空。
已有路径录制节点应先停止，避免重名服务。轨迹点仍参考后轴中心。

此前局部模式首先接入 PID。原 Pure Pursuit 世界坐标入口保留；2026-10-28 新增的纯跟踪局部专用入口见下文。所有实际几何、增益、转向方向和驱动行为仍待实车验收。


## 纯跟踪 lane_change 局部专用入口（2026-10-28）

此入口新增会话坐标绑定、终点锁停及硬件状态门控，保留原始路径和通用配置。

## 启动预览

```bash
cd /home/orin24/RLcar
source ./setup_env.sh
ros2 launch truck_path_tracking pure_pursuit_lane_change.launch.py
```

该入口默认 `output_enabled:=false`、安全监督禁用、串口桥不启动。固定油门参数为用户指定的 `0.15`，只有安全链允许运动时才输出；它是归一化开度，不是 0.15 m/s。

如果已单独启动同一配置的 `state_receive`，使用 `start_state_receive:=false`，避免重复发布状态。已有其他跟踪、安全监督、油门或串口节点应先正常退出，确保命令链只有一个发布源。

分别在已加载环境的终端观察：

```bash
ros2 topic echo /tracking/controller_status --field data
ros2 topic echo /tracking/safety_status --field data
```

正常预览应看到 `preview_only`。`controller_status` 提供计算得到的期望值和原点信息，但实际运动命令保持零。安全状态会指出首个未满足条件；串口未启动时缺少真实硬件状态属于预期情况。

## 专用配置与停止条件

配置：`src/truck_path_tracking/config/pure_pursuit_lane_change.yaml`。

- 油门固定 0.15；最终速度目标是运行/停止门控信号，不构成速度闭环。
- 横向误差和起点距离上限各 0.30 m，起步朝向误差上限 15°，跟踪朝向误差上限 60°。
- 终点容差 0.15 m，越过终点切平面 0.10 m 锁停。
- 平面实测速度撤销驱动阈值 1.0 m/s，定位与命令超时 0.25 s。
- 急停和连接状态心跳超时 0.25 s；转角反馈和固件状态超时 0.35 s。
- 要求固件标识 `cmd-zgt6-tft-adc-4`，且转角必须来自有效的 ADC 实测反馈。

以上是初始软件限制，未由制动距离或实车标定推导。固定油门不能保证速度；超过速度限制只撤销驱动，不提供主动制动。急停话题必须由真实急停状态源周期发布，不能用恒定 false 的模拟心跳替代。

软件停止、串口故障后的底板保护，以及独立急停实际能否停止车辆，仍需硬件验证。刚体到后轴偏移、轴距、转向正负号/零位/ADC 标定、固件实际烧录版本和停止距离也未在本次测量。场地扩大不代替这些验证。


四包在 Jazzy 构建通过，181 项测试通过；两种合成动捕零输出联调通过。没有访问真实串口或执行车辆运动。完整报告见工作区 `.migration/PURE_PURSUIT_FIX_20261028.md`。


## 锁存式命令急停（2026-10-28）

所有加载当前安全监督代码的入口，启动/重启均默认软件急停锁定。

## 命令

在与控制节点相同 ROS 域、已加载工作区环境的终端执行：

```bash
cd /home/orin24/RLcar
source ./setup_env.sh
```

触发急停：

```bash
ros2 service call /trajectory_tracking/emergency_stop std_srvs/srv/SetBool "{data: true}"
```

服务回调立即禁用跟踪、清零安全监督的速度和转角输出，并发布 `safety_enabled=false`，不经过普通运动变化率限制。固定油门控制器收到零目标后输出零油门。锁定状态会持续保留，无须持续发送命令；后续跟踪指令和外部急停的 false 消息不会清除此锁定。

解除软件急停：

```bash
ros2 service call /trajectory_tracking/emergency_stop std_srvs/srv/SetBool "{data: false}"
```

解除后仍禁用跟踪、保持零输出。必须在定位、外部急停心跳、转角反馈、连接、固件等原有检查全部通过后，另外请求原有的 `/trajectory_tracking/enable` 服务，才可能恢复控制。解除请求本身也会先禁用并清零，不保留先前的使能状态。

查看软件急停锁定：

```bash
ros2 topic echo /tracking/software_emergency_stop --once --qos-durability transient_local
```

查看完整安全状态：

```bash
ros2 topic echo /tracking/safety_status --field data
```

新增字段：`software_emergency_stop`、`external_emergency_stop`、`external_emergency_heartbeat_fresh`。软件锁定时 `ready=false`、`reason="software emergency stop is latched"`。

## 与外部急停的关系

`/truck/emergency_stop` 仍为独立外部状态输入，原有心跳超时检查保留。软件急停服务不向该话题伪造心跳，也不清除外部急停。新状态话题 `/tracking/software_emergency_stop` 是只读输出，发布 false 到该话题不会解除软件锁定。

因此，软件急停已解除但安全状态仍报告 `emergency-stop heartbeat missing or stale` 时，表示原有外部急停源尚未提供有效心跳，并不是软件急停服务失败。本次没有取消此条件。

服务 `success=true` 表示上位机已处理请求并发布零目标，不表示 STM32 已收到、车轮已静止或机械制动已生效。当前停止动作是撤销驱动并将转角目标归零；真实响应和滑行距离仍待实测。命令需要 ROS 通信可达，独立硬件急停仍有不同作用。


193 项测试及隔离服务联调通过。详情见工作区 `.migration/SOFTWARE_ESTOP_20261028.md`。


## Localization last-true timeout (2026-11-10)

Safety, Pure Pursuit and PID now require a true localization flag within `localization_valid_timeout: 0.25` seconds. False messages do not refresh the deadline or immediately discard an otherwise valid pose. Startup still requires a true; expiry stops, and recovery never automatically enables safety. Odometry validity/freshness, command, feedback, firmware, connection and emergency gates remain independent. See `/home/orin24/RLcar/LOCALIZATION_TRUE_TIMEOUT_20261110.md`.
