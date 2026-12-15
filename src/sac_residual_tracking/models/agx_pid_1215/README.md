# AGX 98 kg 普通 PID + ETH v2 TCM 200K

这个模型在四个随机化 AGX 环境以 0.45 m/s 训练了 200,000 步。前 40,000 步由预测 Pure Pursuit 教师初始化 Actor，后 160,000 步联合优化 SAC 和教师模仿损失。

- `final_model.pt` 保存训练检查点，和原始权重逐字节一致。
- `actor.pt` 用 RLcar 的 `ResidualPolicy` 加载。
- `actor.onnx` 提供 FP32 确定性推理。张量 `obs` 是 `[1, 224]`，张量 `action` 是 `[1, 1]`。
- `deployment_config.json` 保存字段顺序、单位、归一化除数、控制参数和校验和。
- `original_evaluation_rmse_by_delay.csv` 记录原两条路线的分时延对照。`test_paths_evaluation_summary.json` 记录四条 YAML 轨迹的评估。

## 观测与转向

每 50 ms 调用一次 `history.step(sensor_frame, previous_sent_deg=sent_deg)`。前者按 `ETH_V2_SENSOR_NAMES` 顺序提供一份已送达的 13 维传感器包，后者单独读取本地上次发送且已限幅的总转角，单位为度。缓冲将两者合并并逐项归一化，返回按从旧到新排列的 16 帧，展平为 224 维。复位后用首帧填充历史。误差变化率由发送前相邻的 50 ms 物理采样差分得到，航向差先回绕。

五个曲率从投影里程沿参考路径插值得到。预瞄里程增量等于非负实测纵向速度乘以 0、0.25、0.50、0.75 和 1.00 秒。横向误差以路径左侧为正，AGX 的侧偏角由后轴速度计算。

Actor 输出归一化的转向残差目标。将输出乘以 32°，对残差按每 50 ms 最多 5° 的变化量限幅，再与普通 PID 的基础转角相加。发送端总转角限幅为 ±0.4 rad。普通 PID 的空间预瞄距离是 0.50 m，预瞄、航向和曲率前馈增益依次为 35、1.2 和 0.7。预测教师只在训练阶段使用。

在 RLcar 根目录运行离线示例。

```bash
python3 example_inference.py --model-dir residual_RL/models/agx_eth_v2_pid_200k_1215
```

四条轨迹的 8 个 AGX 工况共回放 5,422 个控制步，部署端和训练端的观测历史逐元素一致。ONNX 与 PyTorch 在 256 个 AGX 输入和 65 个合成输入上对照，最大绝对误差为 4.03×10⁻⁷。包内包含 Jetson TensorRT 构建脚本与验证输入。
