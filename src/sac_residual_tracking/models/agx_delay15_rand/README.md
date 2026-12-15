# agx_delay15_randomized 部署包

权重来自 `RLtruck/Results/nn_model/tcm_200k_agx98kg_predictive_delay15_dense_4env/final_model.pt`。四个 AGX 实例使用 98 kg 车模并行训练 200,000 步。两条路线分别使用名义车模和随机化车模，实际采样 297 个不同的时延四元组。观测和指令链路各自的训练时延上限是 15 个 50 ms 控制步，即单向 750 ms。

- `actor.pt` 可由 RLcar 的 `ResidualPolicy` 加载。`actor.onnx` 为 FP32 ONNX，opset 16。
- `obs` 为 `float32[1, 264]`，由 24 帧、每帧 11 个归一化特征按从旧到新拼接。首帧填满初始历史。
- `action` 为 `float32[1, 1]`，即 `tanh(actor_mean)` 后的归一化转角残差目标，范围为 `[-1, 1]`。训练的残差目标上限为 20°，每步变化上限为 2.5°，总转角限制为 ±0.4 rad。
- `base_command_rad` 由接入侧的时间戳补偿 PID 提供。PID 使用延迟反馈、反馈时间戳、历史已发送转角和配置的指令时延范围。配置见 `deployment_config.json`，参考实现位于 `RLtruck/Training/predictive_environment.py`。

导出校验使用两份评估档案去重后的 78 个 AGX 工况，共 2,496 个重放观测和 65 个合成观测。校验样本覆盖固定 15 步以及超出训练上限的 `[15,20,15,20]` 评估工况。导出哈希、推理误差和评估来源见 `onnx_export.json`。

## PyTorch 离线推理

在 `RLcar` 根目录执行。

```sh
python3 example_inference.py --model-dir residual_RL/models/agx_delay15_randomized
```

## 在目标 Jetson 构建 TensorRT

将目录复制到目标 Jetson，在模型目录中执行以下命令。脚本核对哈希，调用本机 `trtexec` 构建 FP32 引擎，并使用随包样本验证输出。通过后生成 `actor_fp32.plan` 和 `tensorrt_export.json`。

```sh
python3 build_tensorrt.py --verify-inputs
python3 build_tensorrt.py
```
