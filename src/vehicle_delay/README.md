# vehicle_delay

参考 `D:\Database\py_car\delay.py` 的离散时延模型，为 RLcar 提供两个独立通道：

1. 动捕状态接收后，延迟交给控制器。
2. 安全监督后的转向命令，延迟交给执行串口桥。

这是软件注入的附加时延，不改变相机实际网络或转向机构的物理时延。

## 时延模型与单位

原 `DelayGenerator` / `DelayBuffer` 原样保存在 `vehicle_delay/vendor/delay.py`，来源校验见 `docs/source_manifest.json`。

- `sample_period` 为采样周期（秒），默认 0.05。
- `state_lower_steps/state_upper_steps` 对应原 ho1/ho2；`control_lower_steps/control_upper_steps` 对应 hi1/hi2。
- 上下界相等为固定时延；不相等为原离散均匀采样模型，每次增大最多一整步，减小可跳变。
- `*_update_steps` 是多久更新一次时延，单位仍是采样步。
- 0.05 s 周期下，4～8 步名义附加时延为 0.20～0.40 s。
- 状态/控制可用不同 seed_scale，默认 1000/2000；设置相同值可复现原模型的相关序列。重启或故障清缓存后，该通道从第 0 步重新计数。

零步仍经过 ROS 定时采样，存在 0～一个采样周期及调度开销；不是物理零延迟。实际状态年龄和控制缓存年龄见 `/delay/status`。不使用 sleep 阻塞接收线程，不按回调数量把 120 Hz 输入当作控制步。

## 接线

```text
state_receive -> /vehicle/odometry ---------------------> 原安全监督
                         |
                         +-> 状态时延 -> /delay/vehicle/odometry -> PID

PID -> 原安全监督 -> /truck/cmd_steering_angle -> 控制时延
                                                        |
fixed_throttle -> /truck/cmd_throttle -------------------+-> /delay/actuation/* -> 串口桥
```

默认只延迟转向，保持与 py_car 中“速度指令不经过转向时延”的分工一致；固定油门仍为 PID 包配置的 0.15。`delay_throttle=true` 时可显式选择对采样后的转角/油门组合一起延迟。两个来源本来是异步 Float32，因此组合只是同一采样时刻的最新值，不声称它们原生同步或带有源生成时间戳。

## 状态新鲜度和停止行为

- 保留原始 Odometry header，不重新盖时间戳，不生成虚构初始状态。
- 缓存未暖机时状态无效；时延增加而重复选中同一帧时，不重复发布旧帧为新数据。
- 延迟 PID 使用显式 `max_pose_age` 允许预算，并启用 `allow_state_hold`；原时间戳仍有上限，延迟器有效性心跳仍受原 `pose_timeout` 约束。
- 原安全监督仍看未加人工时延的原始定位及有效性；实际来源断流检查没有扩展为“实验时延”。
- 急停、目标到达、原定位无效、控制器无效、安全监督禁用、零/非法油门都不经过时延，立即清空控制缓存并输出零。
- 初次运行及每次停止恢复后，要收到全新的转向/油门输入并重新暖机；不重放本节点旧会话内的转向。
- 串口仍由唯一的原串口桥持有；集成入口给桥设置独立的 `execution_timeout`（默认 0.25 s）检测中继中断。

这些是软件退出策略，不构成机械刹车或独立硬件急停。实际停车距离和 ROS 调度延迟仍需实测。

## 构建

```bash
cd /home/orin24/RLcar
source ./setup_env.sh
colcon build --symlink-install --packages-up-to vehicle_delay
source ./setup_env.sh
```

## 与 PID 一起启动

默认两个通道均为 0 步，PID 输出禁用、串口关闭：

```bash
ros2 launch vehicle_delay pid_tracking_delay.launch.py
```

两个通道都使用 4～8 步：

```bash
ros2 launch vehicle_delay pid_tracking_delay.launch.py \
  delay_params_file:=/home/orin24/RLcar/src/vehicle_delay/config/delay_4_8.yaml \
  path_file:=/home/orin24/RLcar/data/recorded_path.yaml
```

需先有该实际路径文件；当前 PID 包缺少默认占位路径，必须显式传入存在且坐标正确的 path_file。两个入口都保持预览模式，不发送非零控制。后续真正输出仍需显式打开 PID 输出、真实串口并使能既有安全监督，本次没有执行这些操作。

该入口已包含 PID 和接收链，不能同时再启动原 PID/接收 launch。`params_file`、`state_params_file`、`actuation_params_file` 及 PID 的常用显式参数均可传入；原固定油门和增益不会因加入时延而改动。

## 单独运行中继

```bash
ros2 launch vehicle_delay delay.launch.py \
  params_file:=/home/orin24/RLcar/src/vehicle_delay/config/delay_4_8.yaml
```

单独运行只是创建新输出话题；必须将控制器输入和串口桥输入改接到这些输出，才会作用于闭环。推荐使用上面的集成入口完成接线。修改采样周期时应同时修改 PID 控制周期，避免控制步含义变化。

## 配置与诊断

配置目录：`/home/orin24/RLcar/src/vehicle_delay/config/`。
`delay.yaml` 是零步默认配置，`delay_4_8.yaml` 是随机时延示例；只想延迟一个通道时将另一通道上下界均设为 0。

延迟输出话题为 `/delay/vehicle/odometry`、`/delay/vehicle/estimated_speed`、`/delay/vehicle/localization_valid`、`/delay/actuation/steering_angle`、`/delay/actuation/throttle`。原始 TF 保留真实当前位姿，不重复广播同名的延迟 TF。

`/delay/status` 区分请求步数、名义秒数、状态/控制缓存年龄、暖机状态和退出原因。当前 Float32 控制接口没有原始命令生成时间，因此控制诊断只量到本中继的采样/缓存阶段，不当作实际执行器总时延。

测试使用 `ROS_DOMAIN_ID=217`、合成状态及 dry-run，不作为实车验证。真实动捕延迟、几何、PID 参数及油门仍需独立验证。


## 局部坐标输入（2026-10-28）

默认 delay.yaml 和 delay_4_8.yaml 现在从 /vehicle/local_odometry 和
/vehicle/localization_valid_local 注入状态时延，先建立局部原点再缓冲。
安全监督保持原始 /vehicle/odometry 和 /vehicle/localization_valid，
不经过局部或人为时延输出。PID、源节点的逻辑局部坐标与原点 topic 必须
一致，否则组合启动拒绝。延迟输出保留原 session frame 和采样时间戳。

与原世界 PID 组合时，应同时选择两个 world profile：

```bash
ros2 launch vehicle_delay pid_tracking_delay.launch.py \
  params_file:=/home/orin24/RLcar/src/py_car_pid_tracking/config/pid_tracking_world.yaml \
  delay_params_file:=/home/orin24/RLcar/src/vehicle_delay/config/delay_4_8_world.yaml
```

delay_world.yaml 为零步世界模式；delay_4_8_world.yaml 为4～8步世界模式。
仅裸运行 relay、不加载 profile 时，类默认仍兼容原始世界输入。
原控制时延、停机旁路及固定油门 0.15 不变。所有组合默认保持预览、
串口关闭；本文命令不使能车辆运动。
