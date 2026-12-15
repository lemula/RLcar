# tcm_200k_agx_predictive_4env 部署包

权重来自 `RLtruck` 的 `Results/nn_model/tcm_200k_agx_predictive_4env/final_model.pt`。该模型在四个 Unity AGX 实例合计训练 200,000 步。`actor.pt` 为 `ResidualPolicy` 所需的 Actor 权重，`actor.onnx` 为 FP32 ONNX，opset 16。

- `obs` 为 `float32[1, 264]`，由 24 帧归一化后的 11 个特征按从旧到新拼接。首个观测用于填满初始历史。控制周期为 50 ms。
- `action` 为 `float32[1, 1]`，即 `tanh(actor_mean)` 后的归一化转角残差目标，范围为 `[-1, 1]`。训练中使用 20° 残差目标上限和每步 2.5° 变化上限，再与基准转角相加并限制总转角至 ±0.4 rad。
- `base_command_rad` 由接入侧的时间戳补偿 PID 提供。其输入包含延迟反馈、反馈时间戳、历史已发送转角和配置的指令时延范围。`deployment_config.json` 记录了观测特征、缩放和补偿参数。观测使用 0.50 m 预瞄，补偿 PID 使用 0.16 m 预瞄。参考实现位于 `RLtruck/Training/predictive_environment.py`。
- 已从 26 个 AGX 工况重放抽取 832 个观测，并测试 65 个合成观测。PyTorch 与 AGX 原日志的归一化动作逐样本一致。ONNX Runtime 与 PyTorch 的最大动作差为 `7.153e-7`，完整校验记录见 `onnx_export.json`。

## PyTorch 离线推理

在 `RLcar` 根目录执行。

```sh
python3 example_inference.py --model-dir residual_RL/models/tcm_200k_agx_predictive_4env
```

## 在目标 Jetson 构建 TensorRT

将整个目录复制到目标 Jetson，在模型目录中执行以下命令。脚本会校验文件哈希，用该设备的 `trtexec` 构建 FP32 引擎，并用随包样本验证输出。通过后生成 `actor_fp32.plan` 和 `tensorrt_export.json`。本包的 PyTorch 和 ONNX 验证已完成，TensorRT 引擎在目标设备上构建和验证。[NVIDIA TensorRT 引擎兼容性](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html#engine-portability)

```sh
python3 build_tensorrt.py --verify-inputs
python3 build_tensorrt.py
```
