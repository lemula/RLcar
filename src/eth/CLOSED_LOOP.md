# ETH 实车闭环操作说明

闭环入口默认加载 eth_1214，支持 4s.yaml、1lane.yaml、5right.yaml 和 6tanh.yaml。两条新增路线的启动参数分别为 path_file:=5right.yaml 和 path_file:=6tanh.yaml。5 号后轴起点为场地坐标 (3.800, 3.460) m，6 号为 (1.950, 3.380) m，均沿场地 +X 朝向。保留原轨迹和时延设置时，无需额外指定 model_dir。显式选择 PP4 可传入 model_dir:=pp4。下方 PP4 示例和离线结果保留作对照。

安装目录为 /home/orin24/RLcar/src/eth。ROS 2 Jazzy 包沿用 eth_shadow。闭环入口为 eth_tracking.launch.py，算法为 TCN-GRU 第四轮学生，独立输出前轮转向增量。没有叠加 PID 或 SAC。只读 shadow 和 test_paths 入口保持独立。

**验证边界**　仅验证了软件构建、单测、内存仿真和关闭输出的启动。没有启动 ACTIVE 串口、解除实车急停、使能或行驶。此前理想模型下仅 U 形达到 0.10 m 终点范围。缩比、侧偏、转向映射、起步油门、停车距离、外廓净空和定位偏置均未通过实车验证。控制器的误差阈值无法保证车身不越过场地边界。

## 一、每个终端加载环境

```bash
ssh orin24@192.168.31.50
cd /home/orin24/RLcar
source ./setup_env.sh
```

## 二、无硬件检查

复测闭环核心逻辑时，可在加载环境后执行 `python3 src/eth/check_closed_loop.py`。可加 `--paths 2u.yaml --delay 4,8,4,8`。程序不初始化 ROS。采用 0.51 m 轴距、理想恒速 0.15 m/s、50 ms 步长，近似监督层转向变化率上限 0.4 rad/s。忽略实际油门响应、制动、打滑、串口和定位误差。下表为本次 Jetson 内存回放，每格列出停止原因和已运行段横向 RMSE，单位为 m。未完成的路径不能按全程误差比较。

| 路径 | 0,0,0,0 | 8,9,8,9 |
|---|---|---|
| 1lane.yaml | 距离或航向超限 0.249 | 距离或航向超限 0.245 |
| 2u.yaml | 到达 0.104 | 终点偏差过大 0.090 |
| 38.yaml | 终点偏差过大 0.171 | 到达 0.081 |
| 4s.yaml | 距离或航向超限 0.133 | 距离或航向超限 0.129 |

下列命令用于检验模型与关闭输出的启动流程。

```bash
ros2 run eth_shadow replay
ros2 launch eth_shadow eth_tracking.launch.py model_dir:=pp4 path_file:=38.yaml near_zero_delay:=8,9,8,9 record_experiment:=false
```

默认不启动串口、动捕、安全监督或油门，控制器不创建运动输出发布器。没有输入时会等待局部原点和传感器数据。Ctrl+C 退出。只读算法观察仍可用 ros2 run eth_shadow shadow --ros-args -p path_file:=38.yaml。两种入口不要与实车闭环并行使用。

## 三、仅供后续硬件试验

先确认物理急停可用、软硬件转向方向和零位正确、车辆支撑及周边净空合适、动捕刚体与后轴位置一致，并单独验证制动和低速油门。关闭上一次的控制、串口、时延和动捕进程。以下检查中如果有串口占用或冲突节点，先解决冲突。

```bash
fuser -v /dev/ttyTHS1
ros2 node list
```

摆放车辆后再启动动捕。以首个有效后轴位姿作为每次试验原点，前方为局部 X。局部坐标对齐不会自动标定试验场地。4s 的场地位置及安全余量未知。动捕默认使用 state_receive 安装配置的 169.254.168.180、刚体 truck。现场地址不同时在 launch 末尾加 mocap_ip:=实际地址。已有唯一动捕源时设置 start_state_receive:=false，并核对局部原点是否仍匹配。

| 文件 | 路径 | 长度 |
|---|---|---:|
| 1lane.yaml | 换道返回 | 5.770 m |
| 2u.yaml | U 形掉头 | 18.321 m |
| 38.yaml | 8 字单圈 | 21.792 m |
| 4s.yaml | S 形双移线 | 10.924 m |

终端 A 例子会启动实际串口桥和固定油门节点，安全监督初始禁用并锁存软件急停。仅在已确认硬件急停及适用油门后使用。0.15 来自 PID 固定油门配置，表示归一化油门，未标定对应速度。可以在 0 到 0.20 内显式选择经过验证的正值。

```bash
ros2 launch eth_shadow eth_tracking.launch.py \
  model_dir:=pp4 path_file:=2u.yaml near_zero_delay:=0,0,0,0 \
  start_state_receive:=true start_serial_bridge:=true serial_dry_run:=false \
  output_enabled:=true manual_hardware_estop_ack:=true \
  fixed_throttle:=0.15 record_experiment:=true
```

终端 B 先检查状态。期望 connected、feedback_valid、localization_valid 为真，固件 cmd-zgt6-tft-adc-4，静止时转角、速度及动捕数据正常。此时 software_emergency_stop 为真，enabled 为假。

```bash
ros2 topic echo /tracking/safety_status --once
ros2 topic echo /eth/tracking/status --once
ros2 topic echo /vehicle/local_origin --qos-durability transient_local --once
```

以下操作分开执行。软件急停复位后等观测队列预热完毕。确认 ETH reason 为 ready_to_enable、安全监督 ready 为 true 且 enabled 为 false，再决定是否进行后续使能。

```bash
ros2 service call /trajectory_tracking/emergency_stop std_srvs/srv/SetBool "{data: false}"
ros2 topic echo /eth/tracking/status --once
ros2 topic echo /tracking/safety_status --once
```

**下面这条单独执行后车辆可能立即行驶。**

```bash
ros2 service call /trajectory_tracking/enable std_srvs/srv/SetBool "{data: true}"
```

停止与急停。遇到异常优先使用硬件急停。服务响应只证明软件接收了请求，需独立确认车辆确实停稳。

```bash
ros2 service call /trajectory_tracking/emergency_stop std_srvs/srv/SetBool "{data: true}"
ros2 service call /trajectory_tracking/enable std_srvs/srv/SetBool "{data: false}"
```

停车确认后退出终端 A。主动停止、故障和到达终点均不自动恢复。更换路径或重试前，重新摆车、重启整套 launch 并重新检查。不要通过第二个串口桥或并行 PID 节点接管。

## 四、时延与数据

near_zero_delay 的四个整数依次为观测下限、观测上限、转向执行下限、转向执行上限。每步 50 ms，每通道 0 到 15 步。增加时每次最多增加 1 步，允许重复选择旧观测，缩短时允许跳帧。沿用 vehicle_delay 的逐步随机生成方式，与原训练每 12 步刷新目标的分布存在差异。

| 示例 | 观测附加时延 | 转向附加时延 |
|---|---|---|
| 0,0,0,0 | 无 | 无 |
| 4,8,0,0 | 200 至 400 ms | 无 |
| 0,0,8,8 | 无 | 400 ms |
| 8,9,8,9 | 400 至 450 ms | 400 至 450 ms |

- 观测通道在 ETH 内部通过 vehicle_delay.core.DelayLine 延迟同一采样帧中的位姿误差、差分、速度、横摆角速度、ADC 实测轮角及预瞄。位置和转角来自各自最新有效消息，未作传感器硬同步。后轴侧偏代理为 atan2(vy,vx)，低于 0.05 m/s 置零。
- 上次指令取安全监督之后、执行队列之前的 /truck/cmd_steering_angle，按既有转向符号 -1 变换，实测轮角取 /vehicle/steering_angle。增量限 ±5°、目标限 ±20°，监督层再限速。安全监督始终用实时动捕，启用转向时延时仅将转向经 vehicle_delay 中继至串口桥，油门仍来自 /truck/cmd_throttle。中继的观测通道设置为零，避免重复延迟。看 /eth/tracking/status 的 state_steps 和 /delay/status 的 control_requested_steps，0 执行时延时无中继。
- 纵向沿用固定油门，正的 0.15 m/s 目标用作油门门控。定位和指令超时 0.25 s，反馈超时 0.35 s，不保持失效定位。要求定位、连接、反馈、固件及实测速率满足监督配置。保留 PID 配置中可选的外部急停心跳，外部急停置位仍停车。
- 静止起步接受位置误差 0.15 m、航向误差 15°、速度不超过 0.05 m/s。到匹配点距离超过 0.40 m、航向误差超过 45°、连续 2 s 无前进运动、实际速度超过 1.0 m/s 等情况停止。剩余里程不超过 0.10 m 时停车，距终点超过 0.15 m 判为未达到目标。8 字从零里程连续投影。阈值为软件设置，未经实车验证。
- 结果写入 /home/orin24/RLcar/results 下的新目录，包含 tracking.csv、events.jsonl、summary.json、metadata.json 和图表。ETH 记录话题为 /eth/tracking/status、/eth/control_odometry、/tracking/reference_path。通用记录器的几何误差按最近线段计算，8 字交叉处应同时检查 ETH 里程与支路。通用 PID 专用列不代表 ETH 误差。可用 ros2 service call /tracking_experiment/export std_srvs/srv/Trigger "{}" 请求导出。
