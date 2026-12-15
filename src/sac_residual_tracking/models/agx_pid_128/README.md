# AGX 98 kg 普通 PID＋TCM 200K

模型以 0.45 m/s 为目标车速，在四个 AGX 随机化环境累计训练 200,000 步。正式验收 30/30 完赛，平均全程后轴横向 RMSE 为 2.19 cm，路线 2 为 15/15。分时延指标见 `delay_summary.csv`。[原评估](/home/zhaoshuai/workspace/RLtruck/Results/eval/evaluation_agx98kg_plain_pid_teacher_200k_requested_delays/acceptance.json)

- `final_model.pt` 保存完整 SAC 检查点，其 SHA-256 为 `99dd4ed2845d7a0738f726fe8bb0652efcc999f4541353fe0862294088caffda`。
- `actor.pt` 使用 RLcar 的 `ResidualPolicy`。 `actor.onnx` 为 FP32、opset 16，张量 `obs` 的形状为 `[1,512]`，`action` 的形状为 `[1,1]`。
- `deployment_config.json` 保存观测顺序、归一化比例和控制参数。 `onnx_export.json` 保存校验信息。

## 观测和动作

`history_path_target` 按时间从旧到新排列 32 帧，每帧 16 个输入。初始时用第一帧填满历史。通过 `policy.new_history()` 创建对应的历史缓冲，并通过 `step()` 传入数据包实际年龄、三个参考曲率和剩余路程。

以普通 PID 的 0.50 m 空间预瞄误差计算所用的参考路径索引为起点，沿弧长在 0.25、0.55、0.85 m 处插值路径曲率。剩余路程从该索引算到参考终点，特征上限是 2 m。观测年龄以秒传入，使用最新收到测量的时间戳。

部署用普通 PID 计算基础转角，预瞄、航向和曲率前馈增益依次为 35、1.2、0.7。Actor 输出归一化转向残差目标。输出乘以 32°，按每 50 ms 最多 5° 的变化量限幅，与 PID 转角相加，再把总转角限幅至 ±0.4 rad。姿态预测只参与教师训练。

在 RLcar 根目录运行离线加载示例。

```bash
python3 example_inference.py --model-dir /home/zhaoshuai/workspace/RLcar/residual_RL/models/tcm_pid_path_200k_128
```

ONNX 与 PyTorch 通过了 960 个 AGX 回放输入和 65 个合成输入的对照。TensorRT 构建脚本与探针随包保存，可在目标机运行。

```bash
python3 build_tensorrt.py --verify-inputs
python3 build_tensorrt.py
```
