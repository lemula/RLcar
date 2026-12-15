# tcm_200k_agx_98kg_delay30_randomized_8env 部署包

权重来自 `RLtruck/Results/nn_model/tcm_200k_agx98kg_predictive_delay30_8env/final_model.pt`。8 个 AGX 实例共采样 200,000 步，使用 98 kg 名义车模，并交替运行名义和随机化回合。时延上限为单向 30 个 50 ms 控制步，即 1.5 秒。

- `actor.pt` 可由 RLcar 的 `ResidualPolicy` 加载。`actor.onnx` 为 FP32 ONNX，opset 16。
- `obs` 为 `float32[1, 264]`，由 24 帧、每帧 11 个归一化特征按从旧到新拼接。首帧填满初始历史。
- `action` 为 `float32[1, 1]`，即 `tanh(actor_mean)` 后的归一化转角残差目标，范围为 `[-1, 1]`。训练的残差目标上限为 20°，每步变化上限为 2.5°，总转角限制为 ±0.4 rad。
- `base_command_rad` 由接入侧的时间戳补偿 PID 提供，使用延迟反馈、反馈时间戳、历史已发送转角和配置的指令时延范围。配置见 `deployment_config.json`，参考实现位于 `RLtruck/Training/predictive_environment.py`。

导出校验使用 56 个去重后的 AGX 工况，共 1,792 个重放观测和 65 个合成观测。校验覆盖指定的四个时延组以及单向固定 1.5 秒工况。导出哈希、数值误差和评估档案校验信息见 `onnx_export.json`。

## PyTorch 离线推理

在 `RLcar` 根目录执行。

```sh
python3 example_inference.py --model-dir residual_RL/models/tcm_200k_agx_98kg_delay30_randomized_8env
```

## 在目标 Jetson 构建 TensorRT

将整个目录复制到目标 Jetson，在模型目录中执行以下命令。脚本核对文件哈希，调用本机 `trtexec` 构建 FP32 引擎，并通过随包样本验证输出。通过后生成 `actor_fp32.plan` 和 `tensorrt_export.json`。

```sh
python3 build_tensorrt.py --verify-inputs
python3 build_tensorrt.py
```
