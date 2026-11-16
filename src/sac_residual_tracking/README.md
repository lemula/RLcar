# SAC 转向补偿

沿用 `py_car_pid_tracking` 的局部坐标、预瞄误差和航向误差 PID，在其计算结果上叠加 SAC 残差，送入原安全监督，再由固定油门和串口桥执行。不会同时启动第二个 PID 节点，不在实车上训练。

默认 `compensation_enabled=false`、`output_enabled=false`、串口关闭，仅预览 PID。启动命令：

```bash
cd /home/orin24/RLcar
source ./setup_env.sh
ros2 launch sac_residual_tracking sac_tracking.launch.py
```

若动捕已单独运行，加 `start_state_receive:=false`。不能与其他跟踪/执行链同时运行。

## 模型接口

指定**同次训练**的 `final_model.pt` 和 `config.json`，且先提供与 Jetson Python 3.12/系统匹配的 PyTorch（依赖列于 requirements-inference.txt）。模型默认在 CPU 单线程以确定性均值推理，支持原代码 GRU 和 TCM；不需要 CarSim。

```bash
ros2 launch sac_residual_tracking sac_tracking.launch.py \
  compensation_enabled:=true \
  checkpoint_path:=/absolute/path/final_model.pt \
  training_config_path:=/absolute/path/config.json
```

此命令仍是预览，真实运动输出关闭。配置文件节点键为 `sac_tracking_controller`；默认路径、PID 参数、固定油门 0.15、固件/ADC/连接/急停检查取自接入时的当前 PID 配置。控制频率 20 Hz，模型训练 sample_time 必须是 0.05 s。`/sac_tracking/status` 包含模型加载状态/哈希、故障、基准/补偿/融合转角和推理耗时。

运行时缺少模型、PyTorch、控制指令历史，模型形状不匹配、推理异常/超时或输入失效，均停止输出运动并撤销 controller_valid。推理异常/超时锁定模型故障，需修复并重启；不自动换成 PID 行驶。关闭补偿才明确选择纯 PID。路径重载服务为 `/sac_tracking/reload_path`，原点会话、终点停止及软件急停保持原控制链的语义。

## 与训练代码对齐

- 从本机 `residual_RL` 迁移 `config.py`、`networks.py`、`TCM.py`、`sac_agent.py`、`replay_buffer.py` 到 vendor，仅改相对导入。来源哈希见 docs/source_manifest.json。部署仅加载 actor，不构造 critic/优化器。
- 观测按旧到新拼接 8 帧，每帧依次是 `[heading_error_rad, heading_error_delta_rad, preview_error_m, preview_error_delta_m, applied_command_deg, applied_command_delta_deg, curvature_per_m]`，共 56 个 float32。首帧重复填满，差分是相邻控制周期之差，不除以 dt；无归一化 scaler。
- 控制历史来自 `/truck/cmd_steering_angle`，撤销 steering_sign 后转为度；它是安全监督后的**指令**，不能替换成 ADC 实测角。实物执行器动作延迟、增益与 CarSim 的 applied_control 是否足够一致，需用模型及录包另行核验。
- 网络输出角度单位为度；残差默认幅值 ±2°、每步 ±0.1°，然后与 PID 相加并按当前总转角上限 ±10° 截断，最后只做一次 steering_sign 和度到弧度适配。部署残差限制不能超过训练限制。
- 保留原 ROS 两状态话题 `/pid_tracking/state`；SAC 的完整输入另发 `/sac_tracking/observation`，残差另发 `/sac_tracking/residual_deg`。
- 控制器禁用/启用转换、定位或原点故障、路径重载、终点会清理残差历史。SAC 单周期耗时超预算会撤销输出；节点卡死仍由原安全监督的命令超时处理。

**原目录当前默认 `use_pid_base=false`。这种配置训练的是无 PID 基础转角的策略，不能直接称为 PID 补偿模型。** 接口要求训练 JSON 显式 `use_pid_base=true`，否则拒绝加载；不要只修改 JSON 来绕过它，应确认实际训练方式或重新训练。

目前尚未提供用户真实 checkpoint 路径，远端原环境也未安装 PyTorch；接口测试/合成权重一致性测试不能证明真实模型有效，实车效果与输入分布适配仍待验证。软件急停命令继续为：

```bash
ros2 service call /trajectory_tracking/emergency_stop std_srvs/srv/SetBool "{data: true}"
```
