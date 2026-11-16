# RLcar：动捕定位与小车轨迹跟踪

本文对应 Jetson 工作区 `/home/orin24/RLcar` 的当前源码和配置。系统为 Ubuntu 24.04 / ROS 2 Jazzy：LuMo 动捕提供后轴位姿，控制器选择 Pure Pursuit 或双误差 PID，只输出转向；固定油门经安全监督和 STM32 串口桥执行。`vehicle_delay` 可在 PID 链上分别注入状态和转向指令时延。此工作区没有强化学习训练或策略推理节点。

> 配置中的轴距、后轴偏移、转角符号和 PID 增益仍需针对所用车辆实测。`output_enabled=false`、安全监督启动禁用且软件急停锁存；示例启动命令均保持预览或只接收状态。仅修改 README 不会启动任何车辆节点。

## 1. 目录和文件索引

| 路径 | 作用 |
| --- | --- |
| `README.md` | 本文：入口、目录、参数和复用步骤。 |
| `setup_env.sh` | 在当前 shell 加载 ROS 2 Jazzy、本工作区 `install/` 和 `.python_deps`；使用 `source ./setup_env.sh`。 |
| `requirements-runtime.txt` | 私有 Python 依赖版本：`pyzmq`、`protobuf`。 |
| `.python_deps/`、`.tools/pip.pyz` | 私有依赖及其安装工具；避免覆盖系统 Python 包。 |
| `src/` | 四个 ROS 2 功能包的可编辑源码。 |
| `data/` | 用户录制的世界或局部路径 YAML；运行时产物，不是标定资料。 |
| `build/`、`install/`、`log/` | colcon 构建、安装及日志产物；修改 Python/YAML 后需核对实际加载的是 `src` 还是安装副本。 |
| `test_results/` | 实验日志、状态快照和测试脚本；其中历史阈值与固件版本不代表当前默认配置。 |
| `.migration/` | 迁移备份、旧文件和验证记录；不作为运行配置入口。 |

四个包均有 `package.xml`（依赖声明）、`setup.py`（安装文件和可执行入口）、`setup.cfg`、`resource/`（ament 包索引）和各自的 `README.md`。`state_receive`、`py_car_pid_tracking`、`vehicle_delay` 有 `test/` 自动测试；当前 `truck_path_tracking` 源码目录下没有 `test/`。主要源码逐项如下。

| 包及目录/文件 | 作用 |
| --- | --- |
| `src/state_receive/config/state_receive.yaml` | 动捕地址、刚体、坐标外参、时间戳、速度估计及局部原点参数。 |
| `src/state_receive/launch/state_receive.launch.py` | 只启动接收节点，不启动控制器和串口。 |
| `src/state_receive/state_receive/mocap_pose_adapter.py` | LuMo 订阅、ROS 状态/TF 发布、有效性管理。 |
| `src/state_receive/state_receive/mocap_state.py` | 帧顺序、跳变和跟踪质量检查，后轴位姿与速度计算。 |
| `src/state_receive/state_receive/local_frame.py` | 首次有效后轴位姿归零、会话 ID 和局部坐标变换。 |
| `src/state_receive/state_receive/launch_support.py` | 其他 launch 共用的接收节点配置与覆盖逻辑。 |
| `src/state_receive/state_receive/sdk/` | LuMo SDK 客户端、`.proto` 定义与生成的 `_pb2.py`。 |
| `src/truck_path_tracking/config/tracking.yaml` | 通用 Pure Pursuit、速度 PID、固定油门、安全监督、串口和路径录制参数。 |
| `src/truck_path_tracking/config/pure_pursuit_lane_change.yaml` | 局部 `lane_change` 专用 Pure Pursuit、安全门控、固定油门和串口参数。 |
| `src/truck_path_tracking/launch/` | 通用跟踪、专用局部纯跟踪、录制、执行链和 RViz 入口，详见第 2 节。 |
| `src/truck_path_tracking/path/lane_change_local.yaml` | 从启动原点出发的局部双移线模板。 |
| `src/truck_path_tracking/path/lane_change.yaml` | 旧 `camera_init` 坐标系示例，不能直接用于当前动捕世界。 |
| `src/truck_path_tracking/rviz/tracking_light.rviz` | 轻量 RViz 显示配置。 |
| `src/truck_path_tracking/truck_path_tracking/pure_pursuit_controller.py` | 路径匹配、预瞄转角、起点/终点及局部会话检查。 |
| `src/truck_path_tracking/truck_path_tracking/tracking_session.py` | 局部模板与录制路径的会话原点绑定和重投影。 |
| `src/truck_path_tracking/truck_path_tracking/path_utils.py` | 路径 YAML 解析、插值、曲率等公共几何函数。 |
| `src/truck_path_tracking/truck_path_tracking/safety_supervisor.py` | 命令、定位、急停、反馈、固件、连接及超速门控；负责软件急停锁存。 |
| `src/truck_path_tracking/truck_path_tracking/fixed_throttle_controller.py` | 有效速度门控时输出固定归一化油门。 |
| `src/truck_path_tracking/truck_path_tracking/longitudinal_controller.py`、`longitudinal_control.py` | 可选速度 PID 节点和算法；专用局部纯跟踪及 PID 转向入口不使用它。 |
| `src/truck_path_tracking/truck_path_tracking/stm32_serial_bridge.py`、`stm32_protocol.py` | 唯一串口所有者、ROS 转角 rad ↔ JSON deg、命令编码与 ADC 转角反馈解析。 |
| `src/truck_path_tracking/truck_path_tracking/trajectory_recorder.py`、`trajectory_recording.py` | 路径录制服务、连续性筛选、重采样和 YAML 保存。 |
| `src/truck_path_tracking/truck_path_tracking/mocap_pose_adapter.py`、`mocap_state.py` | 迁移前的兼容实现；常用 launch 使用 `state_receive` 包的接收节点。 |
| `src/py_car_pid_tracking/config/pid_tracking.yaml`、`pid_tracking_world.yaml` | 局部 / 动捕世界双误差 PID 配置；前者是默认 profile。 |
| `src/py_car_pid_tracking/launch/pid_tracking.launch.py` | 组合接收、PID、安全监督、固定油门及可选串口。 |
| `src/py_car_pid_tracking/path/lane_change.yaml` | 旧 `camera_init` 示例；使用动捕时需选正确坐标系的路径。 |
| `src/py_car_pid_tracking/py_car_pid_tracking/controller.py`、`pid_node.py` | PID 算法包装和 ROS 节点；状态为预瞄横向误差、航向误差。 |
| `src/py_car_pid_tracking/py_car_pid_tracking/path_origin.py` | 录制局部路径的原点读取及会话重投影。 |
| `src/py_car_pid_tracking/py_car_pid_tracking/vendor/` | 从 `py_car` 保留的 PID、预瞄误差与匹配逻辑。 |
| `src/py_car_pid_tracking/docs/` | 迁移源码清单与一致性记录。 |
| `src/vehicle_delay/config/` | 0 步、4～8 步，以及对应世界坐标的四套时延 profile。 |
| `src/vehicle_delay/launch/delay.launch.py`、`pid_tracking_delay.launch.py` | 单独中继 / 与 PID 组合的入口。 |
| `src/vehicle_delay/vehicle_delay/core.py`、`delay_node.py`、`settings.py` | 离散步时延缓冲、ROS 节点、默认参数和停止清缓存逻辑。 |
| `src/vehicle_delay/vehicle_delay/launch_support.py` | 组合启动时检查状态、PID、安全和串口话题接线及采样周期。 |
| `src/vehicle_delay/vehicle_delay/vendor/delay.py`、`docs/` | `py_car` 时延生成器及来源记录。 |

`__init__.py` 用于标记 Python 包；各包 `test/test_*.py` 分别覆盖控制计算、路径/局部原点、接收有效性、时延、launch 接线和退出清理；`docs/source_manifest.json`、`docs/source_parity.json` 是移植时的来源与一致性记录，均不参与实时控制。启动文件逐项如下，避免把同一功能的多个入口同时运行：

| 其他源码与测试文件 | 作用 |
| --- | --- |
| `state_receive/sdk/LuMoSDKClient.py` | 连接 LuMo、订阅刚体帧；两个 `Luster*.proto` 是消息定义，对应 `Luster*_pb2.py` 为生成的解析代码。 |
| `py_car_pid_tracking/vendor/common.py`、`pid_controller.py`、`preview_error.py`、`tracking_logic.py` | 从原项目移植的公共结构、PID、预瞄误差和轨迹匹配计算。 |
| `vehicle_delay/vendor/delay.py` | 原项目的离散时延生成器和缓冲器；本项目的门控在 `core.py`、`delay_node.py`。 |
| `state_receive/test/test_mocap_state.py`、`test_local_frame.py`、`test_local_node.py`、`test_shutdown_cleanup.py` | 帧/速度校验、局部坐标、ROS 接收节点和退出清理。 |
| `py_car_pid_tracking/test/test_controller.py`、`test_pid_node.py`、`test_local_pid.py`、`test_path_origin.py`、`test_shutdown_cleanup.py` | PID 计算、节点状态、局部会话、路径重投影和退出清理。 |
| `vehicle_delay/test/test_core.py`、`test_delay_node.py`、`test_launch_contract.py` | 离散时延、节点停机清缓存和组合启动接线。 |

| `launch/` 下的文件 | 作用 |
| --- | --- |
| `state_receive/state_receive.launch.py` | 单独接收动捕。 |
| `truck_path_tracking/tracking.launch.py` | 通用 Pure Pursuit + 可选录制、纵向控制、串口和 RViz。 |
| `truck_path_tracking/mocap_tracking.launch.py` | 动捕跟踪兼容入口。 |
| `truck_path_tracking/tracking_light_rviz.launch.py`、`mocap_tracking_light_rviz.launch.py` | 在对应跟踪入口上加载轻量 RViz。 |
| `truck_path_tracking/pure_pursuit_lane_change.launch.py` | 局部双移线纯跟踪专用入口；保留外部急停心跳要求。 |
| `truck_path_tracking/pure_pursuit_software_estop_test.launch.py` | 人工硬件急停现场模式；显式确认后覆盖外部急停话题要求。 |
| `truck_path_tracking/record_local_path.launch.py` | 只录制带原点信息的局部路径。 |
| `truck_path_tracking/actuation.launch.py` | 独立纵向控制和串口执行链。 |
| `py_car_pid_tracking/pid_tracking.launch.py` | 双误差 PID 转向 + 安全监督 + 固定油门。 |
| `vehicle_delay/delay.launch.py` | 只运行延迟中继，需自行接线。 |
| `vehicle_delay/pid_tracking_delay.launch.py` | 延迟中继与 PID 组合，检查话题和采样周期。 |

## 2. 选择运行入口

先在 Jetson 的**每个新终端**运行：

```bash
cd /home/orin24/RLcar
source ./setup_env.sh
```

| 目的 | 启动文件 | 默认行为与选择 |
| --- | --- | --- |
| 只看动捕 | `ros2 launch state_receive state_receive.launch.py` | 不启动控制和串口；读取 `state_receive.yaml`。 |
| 录制局部路径 | `ros2 launch truck_path_tracking record_local_path.launch.py` | 需已有唯一 `state_receive`；只启动录制器。 |
| 局部纯跟踪预览 | `ros2 launch truck_path_tracking pure_pursuit_lane_change.launch.py` | 使用 `lane_change_local.yaml`、固定油门配置 0.15；控制输出默认禁用，串口不启动。 |
| PID 转向预览 | `ros2 launch py_car_pid_tracking pid_tracking.launch.py path_file:=/home/orin24/RLcar/src/truck_path_tracking/path/lane_change_local.yaml` | 局部双误差 PID，固定油门配置 0.15；该路径仅供预览，实际运行应改为已验证路径。 |
| PID + 人工时延预览 | `ros2 launch vehicle_delay pid_tracking_delay.launch.py path_file:=/home/orin24/RLcar/src/truck_path_tracking/path/lane_change_local.yaml` | 状态/转向各 0 步默认 profile；该路径仅供预览。 |
| 通用跟踪 | `ros2 launch truck_path_tracking tracking.launch.py path_file:=/绝对路径/世界路径.yaml` | 默认动捕世界输入、Pure Pursuit + 速度 PID；专用局部试验推荐上一行纯跟踪入口。 |
| 仅执行链 | `ros2 launch truck_path_tracking actuation.launch.py` | 不生成跟踪速度目标；仅用于独立联调。 |

`tracking_light_rviz.launch.py`、`mocap_tracking_light_rviz.launch.py` 为跟踪入口加 RViz；`mocap_tracking.launch.py` 是兼容动捕跟踪入口。`pure_pursuit_software_estop_test.launch.py` 是现场专用配置：必须显式 `manual_hardware_estop_ack:=true`，只在人工可操作独立硬件急停且场地已清空时使用；它在启动时覆盖 `require_emergency_topic=false`，不能当作通用安全配置。所有跟踪入口禁止并行启动同一接收、控制器、安全监督或串口桥；如果 `state_receive` 已单独运行，组合入口设 `start_state_receive:=false`。

**当前源码清单中没有**通用 `tracking.launch.py` 默认引用的 `path/example_path.yaml`，也没有 PID 节点在 `path_file` 为空时寻找的 `example_path_local.yaml`。因此以上命令明确传入 `path_file`；不能将这些缺失的默认示例当作可运行路径。现有 `lane_change_local.yaml` 仅是几何模板，并非实车路径验收结果。

常见 launch 覆盖：`state_params_file` 指接收 YAML；`params_file` 指当前入口的控制器 YAML；PID/时延组合的 `actuation_params_file` 指安全、油门和串口 YAML；`delay_params_file` 指时延 YAML。`path_file`、`output_enabled`、`fixed_throttle`、`preview_distance`、`mocap_ip`、`rigid_body_id`、`rigid_body_name` 等可由相应入口显式覆盖。优先级通常是节点默认值 < YAML < 显式 launch 覆盖；具体支持的参数以 `ros2 launch <包> <文件> --show-args` 为准。专用纯跟踪入口的 `fixed_throttle` launch 默认值为 `0.15`，会覆盖其 YAML 值。

## 3. 数据流、单位和坐标

```text
LuMo 192.168.2.5:6868 -> state_receive -> 世界后轴 /vehicle/odometry
                                         -> 局部后轴 /vehicle/local_odometry
局部状态 -> Pure Pursuit 或 PID -> /tracking/raw_steering_angle
世界原始状态 + 控制器有效性 + 急停/反馈/固件 -> safety_supervisor
  -> /truck/cmd_steering_angle (rad) + /truck/cmd_speed (m/s 门控)
/truck/cmd_speed -> fixed_throttle_controller -> /truck/cmd_throttle (归一化)
转角 + 油门 -> 可选 vehicle_delay -> stm32_serial_bridge -> /dev/ttyTHS1
STM32 ADC 实测转角 -> /vehicle/steering_angle (rad)
```

动捕输入位置为 **mm**，`position_scale: 0.001` 后 ROS 中为 **m**；Z 向上。当前配置**假定**刚体 X 指车头，刚体原点对应旧雷达原点；`rear_axle_in_rigid_m: [-0.7, 0, 0]` 是沿用值。2026-10-30 当前刚体改为 `truck`/ID 3 后，实车前进与局部负 X 位移不一致，刚体轴向和后轴偏移须重新标定。`wheelbase: 0.51` 也需测量。`mocap_world` 由动捕系统定义，`/vehicle/odometry` 不归零。`tracking_local` 在接收节点启动后首个速度就绪的后轴位姿上建立；实际会话 frame 是 `tracking_local__<session_id>`，定位丢失后不会自动重置。局部路径模板从本次起点及车头方向放置；带 `local_origin` 的录制路径可通过同一动捕世界重投影到新会话。不同世界标定不能直接复用录制路径。

安全条件随入口使用的 YAML 而变。`pure_pursuit_lane_change.yaml` 开启外部急停心跳、实测转角、固件 ID、STM32 连接和实测超速检查。通用 `tracking.yaml` 没有开启这些附加硬件门控；它的 PID/通用跟踪入口仍有软件急停锁存、定位和命令超时检查，但不能把专用入口的硬件门控视作已继承。复用 PID 时应根据实际急停和反馈接线显式配置这些检查。

ROS 转角为 **rad**，`*_deg` 和 STM32 JSON `steering` 为 **deg**；`/truck/cmd_steering_angle` 是目标，`/vehicle/steering_angle` 是 ADC 实测反馈。速度为 **m/s**，`fixed_throttle: 0.15` 是归一化油门请求，既不是 0.15 m/s，也不等于电调实际驱动百分比。当前配套 STM32 固件把该请求按 50% 比例映射，整数取整为约 8% 驱动；更换固件时须重新核对映射。串口命令为换行分隔的 `truck_control` JSON，包含 `steering`、`throttle` 和兼容字段 `brake: 0.0`。

接收配置选用 `uCameraSyncTime`（微秒，`source_timestamp_scale: 1e-6`）检查相对时间；Jetson 与动捕主机时钟未确认同步，Odometry header 仍用本机接收时间。软件注入时延不能代表真实相机、网络或舵机时延。

## 4. 换车、换场地时修改哪些参数

以下均是**修改位置和含义**，数值必须按新车/场地标定。先复制当前 YAML 为新的 profile，再由 launch 的 `*_params_file` 选择；保留原始 profile 便于回退。

| 类别 | 文件和参数 | 当前值、可选值及修改要点 |
| --- | --- | --- |
| 动捕连接 | `state_receive/config/state_receive.yaml`：`server_ip`、`server_port`、`rigid_body_id`、`rigid_body_name` | 2026-10-30 当前 `192.168.2.5:6868`、ID 3 / `truck`；按实际服务器和唯一刚体填写。也可用 `mocap_ip`、`rigid_body_id`、`rigid_body_name` launch 覆盖。 |
| 动捕坐标 | 同文件：`position_scale`、`world_from_mocap_quaternion`、`vehicle_in_rigid_quaternion`、`rear_axle_in_rigid_m` | mm→m 为 0.001；两个 `[x,y,z,w]` 四元数当前为单位旋转；后轴偏移当前 `[-0.7,0,0] m`。轴向/刚体安装变化须重新标定，不能仅改路径 frame。 |
| 状态质量 | 同文件：`velocity_window`、`velocity_min_duration`、`max_sample_gap`、`max_abs_speed`、`max_position_step`、`state_timeout` | 当前 0.15 s / 0.05 s / 0.25 s / 3.0 m/s / 0.3 m / 0.2 s。按采样频率和噪声调整，不能用放大上限掩盖丢帧。 |
| 时间与局部原点 | 同文件：`source_timestamp_field`、`source_timestamp_scale`、`source_timestamp_is_unix`、`local_frame_enabled`、`local_frame_id` | 可选字段 `TimeStamp`、`uCameraSyncTime`、`uBroadcastTime`；当前选择 `uCameraSyncTime`、`1e-6`、`false`、局部坐标开启。只有时钟同步且单位确认后才启用 Unix 源时间检查。 |
| 车体几何/转角 | `pure_pursuit_lane_change.yaml` 或 `tracking.yaml` 的 `pure_pursuit_controller.wheelbase`、`steering_sign`、`max_steering_angle`；`pid_tracking.yaml` 的 `pid_tracking_controller.wheelbase`、`steering_sign`、`steer_limit_deg` | 当前轴距 0.51 m、转向命令符号 -1；纯跟踪上限 0.52 rad，PID 上限 20°。安全监督和串口另有限幅，换车须核对各层符号与限制。 |
| 转角反馈/串口 | 选用的执行 YAML：`stm32_serial_bridge.port`、`baudrate`、`steering_feedback_sign`、`steering_feedback_offset_deg`、`max_feedback_abs_deg`、`max_steering_deg` | 当前 `/dev/ttyTHS1`、115200、反馈符号 -1、偏移 0°、35°/30°。先以实测 ADC 和车轮方向校零。串口只能由一个桥节点占用。 |
| Pure Pursuit | `pure_pursuit_lane_change.yaml` 或 `tracking.yaml`：`lookahead_base`、`lookahead_gain`、`min_lookahead`、`max_lookahead`、`target_speed`、`fixed_speed_mode`、`goal_tolerance`、`max_cross_track_error` | 专用配置预瞄 1～2 m、目标速度 0.15 m/s 仅用于运行门控；`fixed_speed_mode=true` 固定目标，`false` 按路径点速度/曲率等逻辑生成目标。使用固定油门时均不保证实际速度。 |
| PID 转向 | `py_car_pid_tracking/config/pid_tracking.yaml`：`preview_distance`、`kp/ki/kd_yaw`、`kp/ki/kd_preview`、`kff_curvature`、`integral_limit` | 当前首轮候选预瞄 0.3 m；航向 PID 0.8/0/0，预瞄 PID 30/0/0，前馈 0，软件命令限幅 10°。适用于当前约 1.8 倍执行增益，尚未完成 PID 实车验证。 |
| PID 约束 | 同文件：`max_preview_error`、`max_heading_error_deg`、`matching_heading_weight`、`goal_tolerance`、`motion_gate_speed_mps`、`control_rate` | 当前 0.5 m、45°、0.5 m/rad、0.15 m、0.15 m/s、20 Hz。`motion_gate_speed_mps` 仅是运行/停止门控值，非速度闭环设定。 |
| 固定油门 | 专用纯跟踪 YAML 或 PID YAML：`fixed_throttle_controller.fixed_throttle`、`max_throttle`、`target_timeout` | 专用/PID 当前请求 0.15，专用限幅 0.2；旧通用 `tracking.yaml` 的固定油门默认 **0.0**。固件驱动比例另在 STM32 工程配置，不能从 ROS 数值直接推断 PWM。 |
| 速度 PID 可选 | `tracking.yaml`：`longitudinal_controller.kp/ki/kd`、`max_target_speed`、`max_measured_speed` 等；`tracking.launch.py longitudinal_mode:=speed|throttle` | 通用入口默认 `speed`，专用纯跟踪和 PID 入口使用固定油门。速度 PID 的旧增益为占位值，不应与固定油门节点同时驱动同一话题。 |
| 安全门控 | 专用或通用执行 YAML：`tracking_safety_supervisor` 下的 `max_speed`、`max_measured_speed`、`max_steering_angle`、`pose_timeout`、`require_*`、`required_firmware_id`；横向误差阈值在控制器 `max_cross_track_error` | 专用入口当前 `max_speed=0.25 m/s` 是输出目标限幅，`max_measured_speed=1.0 m/s` 是实测超速撤销驱动阈值；两者不同。要求固件 `cmd-zgt6-tft-adc-4`、有效 ADC 反馈与 STM32 连接。1.0 m/s 阈值未证明停车距离安全。 |
| 路径录制 | `tracking.yaml` 的 `trajectory_recorder.*` 或 `record_local_path.launch.py` 的 `output_file` 等 launch 参数 | 调整 `record_min_distance`、`record_min_yaw_change`、`record_max_step`、`record_max_implied_speed`、`resample_spacing`；局部录制还需 `local_origin_topic`，避免原点变化时保存错误路线。 |

### 路径 YAML 如何选择与修改

路径应与**后轴中心**和控制器状态处于同一坐标系。常用格式：

```yaml
frame_id: tracking_local
path_type: local_template
spacing: 0.1
waypoints:
  - {x: 0.0, y: 0.0, yaw: 0.0}
  - {x: 0.5, y: 0.0, yaw: 0.0}
```

`x/y` 为 m，`yaw` 为 rad；至少两个点。解析器也接受顶层 `path` / `poses`，以及点的 `[x,y,yaw,speed]` 等形式，但推荐统一使用 `waypoints` 字典。`speed` 可选，单位 m/s；固定油门不会按点速度闭环。手工局部模板使用 `frame_id: tracking_local`，不带 `local_origin`；录制局部路径会带实际会话 frame 和 `local_origin`，不要手改成模板。世界路径使用 `frame_id: mocap_world`，须在同一动捕标定世界内取得。旧 `camera_init` 路径不能仅改标签使用。启动时以 `path_file:=/绝对路径/路径.yaml` 指定；修改路径后应在安全禁用且车辆静止时调用相应 `reload_path` 服务或重启控制器。

### 时延 profile 和可选参数

| 文件 | 状态步数 / 控制步数 | 输入坐标 |
| --- | --- | --- |
| `vehicle_delay/config/delay.yaml` | 0 / 0 | 局部；默认组合入口。 |
| `vehicle_delay/config/delay_4_8.yaml` | 各自随机 4～8 / 4～8 | 局部。 |
| `vehicle_delay/config/delay_world.yaml` | 0 / 0 | 动捕世界；需同时选 `pid_tracking_world.yaml`。 |
| `vehicle_delay/config/delay_4_8_world.yaml` | 各自随机 4～8 / 4～8 | 动捕世界；需同时选 `pid_tracking_world.yaml`。 |

在 `vehicle_delay.ros__parameters` 中：`sample_period` 为秒，当前 0.05 s，必须等于 PID `1/control_rate`；`state_lower_steps/upper_steps` 是状态时延上下界，`control_lower_steps/upper_steps` 是执行前转向时延上下界，均为**整数步**，满足 `0 <= lower <= upper <= 2000`。上下界相同为固定步时延；不同为离散变化时延。`*_update_steps` 是更新间隔，至少 1；`*_seed_scale` 为正整数，控制可复现实验序列。`delay_throttle=false` 默认只延迟转角，改为 `true` 才将采样后的油门一起延迟。`input_timeout`、`max_timer_gap`、`execution_timeout` 为秒；超时和急停会清空缓存并输出零。0 步仍经过一次定时采样和 ROS 调度，不能当作无物理延迟。

例如仅加 0.10 s 名义状态时延、保持转角通道 0 步：复制 `delay.yaml`，设 `state_lower_steps: 2`、`state_upper_steps: 2`、`control_lower_steps: 0`、`control_upper_steps: 0`，然后将新文件传给 `delay_params_file:=/绝对路径/新配置.yaml`。若改世界坐标，PID 和 delay 必须成对选 world profile；组合入口会检查话题和采样周期是否一致。原始动捕状态始终直达安全监督，不经过人工时延。

## 5. 构建、只读检查和停止

```bash
cd /home/orin24/RLcar
source ./setup_env.sh
colcon build --symlink-install --packages-select state_receive truck_path_tracking py_car_pid_tracking vehicle_delay
source ./setup_env.sh
ROS_DOMAIN_ID=217 colcon test --packages-select state_receive truck_path_tracking py_car_pid_tracking vehicle_delay
colcon test-result --verbose
```

`--symlink-install` 下源码配置通常直接映射到安装目录；复制工作区或改用普通安装时，应重新构建并检查 `ros2 pkg prefix <包名>` 指向当前工作区。不同 ROS_DOMAIN_ID 的终端互相看不到话题和服务。

只读定位检查：

```bash
ros2 launch state_receive state_receive.launch.py
# 另一个已 source 的终端：
ros2 topic echo /mocap/status --once
ros2 topic hz /vehicle/odometry
ros2 topic echo /vehicle/local_origin --once --field data
```

专用纯跟踪预览：

```bash
ros2 launch truck_path_tracking pure_pursuit_lane_change.launch.py \
  path_file:=/home/orin24/RLcar/src/truck_path_tracking/path/lane_change_local.yaml
# 另一个终端：
ros2 topic echo /tracking/controller_status --field data
ros2 topic echo /tracking/safety_status --field data
```

按 `Ctrl+C` 停止入口，并确认没有同名节点仍在运行。真实串口的使能条件是 `start_serial_bridge:=true serial_dry_run:=false`，此时 `/dev/ttyTHS1` 必须只有一个所有者；本 README 的检查命令均不打开它。软件急停服务是 `/trajectory_tracking/emergency_stop`（`std_srvs/srv/SetBool`，`true` 锁存，`false` 仅解除锁存），跟踪还需要单独 `/trajectory_tracking/enable`。`/tracking/software_emergency_stop` 为状态输出；`/truck/emergency_stop` 是独立外部急停状态输入。现场没有该外部话题的硬件状态源时，标准专用入口不会使能，不能把软件急停服务当成该心跳。停止只撤销驱动，不保证主动制动；停车距离与上限 1.0 m/s 的适用性仍需实测。

## 6. 文档与代码的已知差异

- `.migration/` 和 `test_results/` 的历史报告保留了当时的配置，例如 0.35 m/s 或旧固件标识；当前值以**实际 YAML**为准。
- `py_car_pid_tracking` 和通用 `tracking.launch.py` 的无路径默认值会引用当前源码树中不存在的示例文件；运行时显式提供存在且坐标正确的 `path_file`。
- 本文仅记录配置及软件接口，未在本次文档更新中重跑实车；几何、PID、转角反馈零位、固件映射、网络端到端时延和停车距离均需独立标定。


## 自动实验 CSV 与轨迹图片（2026-11-04）

`tracking_experiment` 包已接入两个纯跟踪专用入口、通用 tracking/mocap_tracking、PID 及 PID 时延组合入口，默认 `record_experiment:=true`。每次启动在 `/home/orin24/RLcar/results/时间_随机ID/` 创建独立目录，保存 `tracking.csv`、参考路径、`trajectory.png`、`errors.png`、事件、配置快照和摘要。图片在停止后、每 30 秒检查点、手动导出及正常退出时生成；CSV 每秒 flush，中途急停保留部分数据。

可用启动参数为 `record_experiment:=false`、`results_root:=/自定义目录`、`record_sample_rate:=30.0`。记录器只订阅，不发控制命令。运行中的旧 launch 不会自动加载新节点；下次启动生效。完整字段、异步采样口径、强制退出恢复和保存服务见 [tracking_experiment/README.md](src/tracking_experiment/README.md)。

安全状态新增 `last_automatic_stop` 保存活动期间首次自动停止的原因和时间；停用后的后继错误不覆盖该记录。它是诊断信息，不放宽原有安全门控。


## PID 首轮准备（2026-11-04）

`py_car_pid_tracking/config/pid_tracking.yaml` 已将默认路径、30/0.8 比例增益、0.3 m 预瞄和完整执行门控准备好。标准入口仍是零输出预览；固定油门 0.15，无人工时延，自动 CSV/绘图开启。该 YAML 后加载并覆盖通用 actuation 配置，保留与当前纯跟踪链一致的反馈/固件/连接/定位/速度检查，三层软件转角限幅 10°。人工硬件急停现场模式用 `software_estop_test_mode:=true manual_hardware_estop_ack:=true`，默认关闭，未确认时拒绝启动。详细单位、操作边界及路径重载见 [PID README](src/py_car_pid_tracking/README.md)。本次准备未使能或试驾车辆。


## Localization last-true timeout (2026-11-10)

Safety, Pure Pursuit and PID now require a true localization flag within `localization_valid_timeout: 0.25` seconds. False messages do not refresh the deadline or immediately discard an otherwise valid pose. Startup still requires a true; expiry stops, and recovery never automatically enables safety. Odometry validity/freshness, command, feedback, firmware, connection and emergency gates remain independent. See `/home/orin24/RLcar/LOCALIZATION_TRUE_TIMEOUT_20261110.md`.
