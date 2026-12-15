# ETH v2 车端部署

实车闭环使用 [CLOSED_LOOP.md](CLOSED_LOOP.md) 中的 eth_tracking.launch.py。下文的 shadow 可执行程序保留为独立只读入口。test_paths 是原来的理想模型筛查，未模拟新增安全监督和实车控制程序。

目录根部保存 teacher_car/eth 的完整原始文件，ros2/ 为独立的 ROS 2 Jazzy 包 eth_shadow。原始训练、CarSim 评估仍依赖 Windows 仿真环境。车端仅加载 NumPy FP32 参数，不依赖 PyTorch、CarSim 或 GPU。不要在车端执行原始训练脚本。

## 验证与使用

在 Jetson 的 bash 或 zsh 中运行。replay 仅对比离线数据，无需启动任何车辆节点。

```bash
cd /home/orin24/RLcar
source ./setup_env.sh
ros2 run eth_shadow replay
```

已有动捕和转角数据源时，另开终端启动只读节点。它不会启动动捕、串口桥、安全监督、油门或转向控制器。

```bash
cd /home/orin24/RLcar
source ./setup_env.sh
ros2 run eth_shadow shadow
```

在另一个已加载环境的终端运行 `ros2 topic echo /eth/shadow/status`。valid 只表示本帧完成推理。无数据、过期、异常或低速时输出 valid=false 和原因，清空历史。按 Ctrl+C 结束。没有使能开关，禁止把诊断值直接转发至执行器。

## 输入及解释

- 20 Hz。订阅 /vehicle/local_origin、/vehicle/local_odometry、/vehicle/localization_valid_local、/vehicle/steering_angle 和 /vehicle/steering_angle_valid。里程计按 tracking_local__会话标识 和 rear_axle 校验。使用消息时间差计算误差变化率，接受 25 至 75 ms。定位和反馈超时分别取 0.25 s 和 0.35 s，反馈绝对值上限 35°，纵向速度下限 0.15 m/s。这些仅是诊断筛选值，未做实车标定。
- path_file 默认使用 4s.yaml，与原 lane_change_local.yaml 点列相同。四条测试路径的使用方法见下节。局部模板仍可用绝对路径加载。输入 raw 的 14 列按 ros2/models/interface.json 排列，归一化只做一次。
- 模型沿用 PP4 训练协议，前 15 帧编码，首帧重复填充。第 7 列（从 0 计）来自实测 ADC 反馈，由 rad 转为度，沿用桥内符号。第 8 列是上次 ETH 虚拟累计角，初值 0°。requested_delta_deg 为建议增量，virtual_steering_deg 为虚拟累计值，按仿真协议限增量 ±5°、限幅 ±30°，没有向车发送。未叠加 PID、SAC 或额外时延。异步反馈按最新有效值采样，不保证同一物理时间。
- 仅作旁路观察。动捕后轴速度 atan2(vy,vx) 代替仿真质心侧偏角。参考点、车速、曲率、转向比、正负号、零点、执行器时延和车型尺度未完成迁移标定。仿真速度 25 和 36 km/h，不能用缩比车低速的影子输出推断闭环性能。运行前仍需单独核实动捕、ADC、硬件急停、固件及串口唯一占用情况。

## 四条测试轨迹

原始文件在 /home/orin24/RLcar/src/eth/test_paths，保留输入目录的 YAML、旧版 README 和预览图。旧版 README 及图片仅描述前三条，文件名以实际 YAML 为准。以首点后轴位姿为原点，加载时执行平移与负起始航向旋转，不缩放。用动捕时初始后轴位姿应与轨迹起点、朝向一致。没有标定场地与动捕的绝对变换。4s 的场地摆位和边界余量未知。

| path_file | 形状 | 点数 | 长度 m | 原始起点 x, y, 航向 |
|---|---|---:|---:|---|
| 1lane.yaml | 换道返回 | 232 | 5.770 | 2.240, 0.577, 0° |
| 2u.yaml | U 形掉头 | 734 | 18.321 | 1.000, 0.577, 0° |
| 38.yaml | 8 字一圈 | 873 | 21.792 | 3.920, 1.379, 29.89° |
| 4s.yaml | S 形双移线 | 101 | 10.924 | 0, 0, 0° |

前三条保留原始弧长和曲率，第四条按点间距离累计弧长、由展开后的航向对弧长求导。8 字从里程零开始，以前一投影为中心在后 0.35 m 至前 0.65 m 范围内选线段，按单圈处理，终点预瞄保持末端曲率。短时数据失效清空网络历史，保留路径分支，换动捕原点或重启节点后重新从起点匹配。每次从起点开始。

```bash
cd /home/orin24/RLcar
source ./setup_env.sh
ros2 run eth_shadow test_paths
# 仅做只读推理时选择一条，文件名可换成表中任意一项
ros2 run eth_shadow shadow --ros-args -p path_file:=38.yaml
```

test_paths 无需 ROS 数据或串口。可加 --output 和新的目录路径，生成 summary.json 及逐帧 CSV。replay 按理想位姿、曲率推算的轮角反馈和横摆角速度沿参考线输入 PP4，检查投影里程和模型输出。bicycle 用 PP4 输出推进理想后轴运动学自行车，恒速 0.15 m/s（4s 未指定，沿用前三条），步长 0.05 s，假设轴距 0.51 m、车轮限幅 ±20°，ETH 内部保留 ±30° 虚拟累加，无附加时延或噪声。每帧用上一轮实际模拟轮角反馈。剩余里程和到终点直线距离都不超过 0.10 m 才记 goal。到匹配点距离超过 0.50 m 记 distance_limit，行驶预算为路径长度的 1.5 倍。RMSE 为运行段横向误差均方根。判据仅用于此次筛查，未验证车身边界、场地净空或实车安全性。

## 来源与复验

按项目交接文档选择 pp4_release/student.pt，原始权重与 TorchScript、接口说明均存放在 ros2/models/。deployment.json 记录导出哈希。replay.npz 来自 pp4_full84 的 84 个 CSV，包含首帧、历史窗口建立阶段、中间、末帧及最大绝对请求增量附近的去重样本，共 585 窗口。比较存档 requested_delta_deg，最大允许绝对误差 0.0001°。离线复验不代表闭环实测。

重新构建和测试仅选择本包。原始 protocol.py 与 ros2/eth_shadow/protocol.py 是同一版本的副本。

```bash
cd /home/orin24/RLcar
source ./setup_env.sh
colcon build --packages-select eth_shadow
source ./setup_env.sh
ROS_AUTOMATIC_DISCOVERY_RANGE=OFF colcon test --packages-select eth_shadow --return-code-on-test-failure
colcon test-result --test-result-base build/eth_shadow --verbose
```
