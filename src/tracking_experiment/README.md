# tracking_experiment：自动实验记录

此节点只订阅状态与指令，不发布运动指令、调用使能服务或打开串口。当前纯跟踪两个专用入口、通用 tracking/mocap_tracking、PID 入口及 PID 时延组合默认启动一个记录节点；RViz 包装入口继承对应入口的行为。单独 state_receive、actuation、路径录制入口不启动实验记录器。

每次 launch 创建 `/home/orin24/RLcar/results/YYYYMMDD_HHMMSS_微秒_随机ID/`，包括未使能、未完成轨迹和预览运行，互不覆盖。同一个 launch 中多次使能记在同一目录，以 `safety_enabled` 和 events 区分。

| 文件 | 内容 |
|---|---|
| tracking.csv | 默认 30 Hz 接收快照：时间、参考版本、实际/控制器输入位置、速度、几何横向/航向误差、PID 预瞄误差、原始/安全门控/执行侧转角、实测转角、油门、板端驱动/PWM、状态原因及各通道接收年龄 |
| reference_path.csv / reference_paths.json | 各参考路径版本、坐标会话和采样点 |
| trajectory.png | 参考与实际后轴轨迹；失效/会话切换断开曲线 |
| errors.png | 几何横向、航向和 PID 预瞄误差曲线；纯跟踪没有 PID 预瞄误差时明确标记无样本 |
| events.jsonl | 定位/反馈/连接/使能/急停变化、控制器与安全状态原因变化、原点和路径版本 |
| metadata.json | 参数、输入配置文件内容快照、单位和指标口径 |
| summary.json | 活动期间有效数据的横向 RMSE、最大偏差/速度、使能停止事件、最后状态、源端锁存的首次自动停止原因和图片导出状态 |

所有 ROS 角度为 rad；板端 `_deg` 字段仍为度。CSV 中字段缺失/超时用空格单元格，不伪造为零；`state_usable` 同时要求本机接收/ROS 时间戳新鲜、定位有效、rear_axle 引用与参考会话匹配。不同通道是异步接收快照，不能当作硬件严格同步数据，接收年龄用于判断可用性。几何误差从实际后轴到参考折线的最近投影计算，与控制器内部匹配/预瞄误差不一定相同；指标只统计 `safety_enabled=true` 且状态可用的样本。固定 30 Hz 采样不等于保存全部 120 Hz 动捕原始帧，协议排障仍应另录 rosbag。

CSV 每秒 flush，检测到停止时 fsync；图片和摘要在后台每 30 秒、跟踪退出/到达终点后、手动导出及正常退出时生成。后台绘图失败会在 summary.json 中写 `plots_exported=false` 与错误，CSV 独立保留。内存中最多保留 60000 个绘图样本，超过后图仅包含最近窗口，summary 标记截断；CSV 继续完整流式保存。SIGKILL/断电不能保证最后一秒缓冲或最后图片，已有落盘 CSV 可离线恢复。

启动参数可覆盖：

```bash
# 添加到原有跟踪启动命令；不改变控制器或安全门控参数
record_experiment:=true results_root:=/home/orin24/RLcar/results record_sample_rate:=30.0
# 关闭本次自动记录
record_experiment:=false
```

launch 不会自动重启正在运行的节点，新功能在下次启动入口时加载。如需给已有跟踪单独附加记录器（确保没有第二个记录器）：

```bash
cd /home/orin24/RLcar
source ./setup_env.sh
ros2 run tracking_experiment experiment_recorder
# PID 应增加 --ros-args -p controller_status_topic:=/pid_tracking/status
```

手动请求当前目录刷新（成功表示已排队，文件生成后检查 summary 的 plots_exported）：

```bash
ros2 service call /tracking_experiment/export std_srvs/srv/Trigger "{}"
```

在记录器已停止后，可从 CSV 重建图片：

```bash
ros2 run tracking_experiment export_results /home/orin24/RLcar/results/本次目录
```

节点还支持 `state_timeout_s=0.25`、`signal_timeout_s=0.35`、`checkpoint_interval_s=30.0`、`max_plot_samples=60000` 及各输入话题参数，见 recorder.py。它们只决定记录有效性/导出，不改变车辆安全门限。PID 时延组合记录即时真实位姿、延时后的控制器输入、执行侧延迟指令，便于对照。

安全监督新增 `last_automatic_stop`，在启用状态第一次自动退出时保存触发分支、ROS 时间和输入标志，后续停用状态错误或软件急停操作不会覆盖。下一次重新启用后再次自动停止会更新它；历史由 events.jsonl 保留。tracking_stopped 的其他快照可能晚于触发，以该源端字段为准。该诊断记录不改变停止与使能逻辑。
