# tcm_200k_agx_98kg_delay30_nominal_8env 部署包

权重来自 `RLtruck/Results/nn_model/tcm_200k_agx_98kg_delay30_nominal_8env/final_model.pt`。训练使用 8 个 98 kg 名义 AGX 实例，合计采样 200,000 步。车辆质量、惯量、轮胎摩擦、转向执行器和起始横向位置采用名义设置。通信时延覆盖 `[20,30,20,30]` 和 `[30,30,30,30]`，单位为 50 ms 控制步。

- `actor.pt` 由 RLcar 的 `ResidualPolicy` 加载。`actor.onnx` 是 FP32 ONNX，opset 16。
- `obs` 为 `float32[1, 264]`，由 24 帧、每帧 11 个归一化特征按从旧到新拼接。首帧填满初始观测历史。
- `action` 为 `float32[1, 1]`，即 `tanh(actor_mean)` 后的归一化转角残差目标，范围为 `[-1, 1]`。训练的转角残差目标上限为 20°，每步变化上限为 2.5°，总转角限制为 ±0.4 rad。
- `base_command_rad` 由接入侧的时间戳补偿 PID 提供，使用延迟反馈、反馈时间戳、历史已发送转角和配置的指令时延范围。配置见 `deployment_config.json`，参考实现位于 `RLtruck/Training/predictive_environment.py`。

导出校验使用去重后的 28 个 AGX 工况共 896 个重放观测，以及 65 个合成观测。上一轮指定的四组时延下，最终模型完成两条路线的全部 8 个工况。单向固定 1.5 s 的扩展评估中，路线 2 触发跟踪失败。导出哈希、推理误差和评估来源见 `onnx_export.json`。

## PyTorch 离线推理

在 `RLcar` 根目录执行。

```sh
python3 example_inference.py --model-dir residual_RL/models/tcm_200k_agx_98kg_delay30_nominal_8env
```

## 在目标 Jetson 构建 TensorRT

将整个目录复制到目标 Jetson，在模型目录执行以下命令。脚本校验包内文件哈希，调用本机 `trtexec` 构建 FP32 引擎，并通过随包样本验证输出。通过后生成 `actor_fp32.plan` 和 `tensorrt_export.json`。

```sh
python3 build_tensorrt.py --verify-inputs
python3 build_tensorrt.py
```
