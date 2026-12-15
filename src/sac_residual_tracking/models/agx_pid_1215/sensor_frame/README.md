# ETH v2 的 sensor_frame 生成与采样对齐

`sensor_frame.py` 提供仅依赖 NumPy 的 `SensorFrameEncoder`。路径应已对齐到后轴定位的坐标系，包含一维数组 `x`、`y`、`s` 和 `curvature`，单位分别为 m、m、m、m⁻¹。`s` 从零开始并严格递增。它直接复用训练源文件的 `PathProjection` 和 `measurement_frame`。

1. 源端每 50 ms 用同一时刻的后轴位置、航向、车身坐标系纵横向速度、横摆角速度和实测等效前轮转角调用 `encoder.step()`。输入的角度以 rad 计。该函数将转角反馈换算为度，生成未经归一化的 13 维 `float32` 传感器包。
2. 误差与曲率基于后轴对参考路径的投影。误差率来自源端相邻 50 ms 采样，航向差先回绕。源端保留投影游标和上次误差。每段路线或重新起跑时调用 `encoder.reset()`。
3. 接收端每 50 ms 把该时刻已送达的同一份完整数据包交给 `policy.new_history()` 创建的历史对象。调用 `history.step(packet, previous_sent_deg=last_sent_deg)`，其中 `last_sent_deg` 是本地已发出的最近一次限幅后总转角。输出是展平的 224 维观测。新的回合同时调用 `history.reset()`。

Unity 每完成 5 个 10 ms 物理步采一次观测。位姿、速度、转角反馈和时间戳一起采集。Unity 用两侧实测转向铰链角的正切计算等效转角。Python 后端同时保留实测反馈和执行器目标。训练环境先生成原始观测，再模拟传感器延迟，最后在接收时刻填入本地上次发出的指令。

在 RLcar 根目录运行离线示例。

```bash
PYTHONPATH=. python3 residual_RL/models/agx_pid_1215/sensor_frame/example_sensor_frame.py
```

## 训练端源码快照

以下文件位于 `training_source/`，保留仓库内相对路径。AGX 和评估入口文件用于查阅调用关系，完整仿真依赖 RLtruck 项目。

| 实现 | 快照 |
|---|---|
| 后轴投影、五点曲率预瞄 | [PathProjection](training_source/Assets/control/eth/carsim.py) |
| 误差差分、字段打包、历史缓冲 | [ETH 协议](training_source/Assets/control/eth/protocol.py) |
| AGX 学生观测入口 | [EthV2Tracking](training_source/Assets/control/eth/agx_tracking.py) |
| 50 ms 仿真步、遥测读取和单位换算 | [AGX 后端](training_source/Assets/control/Python/agx_backend.py) |
| 采样、时延、指令和下一步观测的调用顺序 | [AGX 环境](training_source/Assets/control/Python/agx_residual_environment.py) · [时延队列](training_source/rrl_car/delay.py) |
| Unity 原始采样与实测前轮转角 | [TruckTrackingAgent](training_source/Assets/control/TruckTrackingAgent.cs) |
| 四条 YAML 轨迹的起点坐标和航向变换 | [四轨迹评估入口](training_source/Results/eval/eval_eth_v2_test_paths_200k/evaluate_test_paths.py) |
