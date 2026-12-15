# AGX delay15 名义车模部署包

权重来自 `RLtruck/Results/nn_model/tcm_200k_agx_98kg_delay15_nominal_4env/final_model.pt`。训练使用 4 个 Unity AGX 实例，共 200,000 个环境步。质量、惯量、摩擦、转向执行器和起始位置采用 98 kg 车模的名义设置。反馈和指令链路的时延上限均为 15 个控制步（750 ms）。训练覆盖 292 组收发时延组合，两条链路各覆盖 136 种整数上下限区间。

- `actor.pt` 由 RLcar 的 `ResidualPolicy` 加载。`actor.onnx` 为静态 FP32 ONNX，opset 16。
- `obs` 为 `float32[1, 264]`。从旧到新排列 24 帧，每帧 11 个归一化特征。首帧填满初始历史。
- `action` 为 `float32[1, 1]`，取 `tanh(actor_mean)` 后得到归一化转角残差目标，范围为 `[-1, 1]`。训练残差目标上限为 20°，每步变化上限为 2.5°，总转角限制为 ±0.4 rad。
- `base_command_rad` 由接入侧的时间戳补偿 PID 提供。控制器使用延迟反馈、反馈时间戳、历史已发送转角和配置的指令时延范围。配置见 `deployment_config.json`，参考实现位于 `RLtruck/Training/predictive_environment.py`。

导出校验覆盖 62 个 AGX 工况的 1,984 条重放观测和 65 条合成观测。冻结权重完成 62/62 个工况，包含两条路线上的双向固定 750 ms 工况。权重哈希、ONNX 推理误差和评估来源见 `onnx_export.json`。

## PyTorch 离线推理

在 `RLcar` 根目录执行。

```sh
python3 example_inference.py --model-dir residual_RL/models/agx_delay15_nominal
```

## 在目标 Jetson 构建 TensorRT

将整个部署目录复制到目标 Jetson，在模型目录执行以下命令。脚本检查文件哈希，调用目标机的 `trtexec` 构建 FP32 引擎，并使用随包样本验证输出。验证通过后生成 `actor_fp32.plan` 和 `tensorrt_export.json`。

```sh
python3 build_tensorrt.py --verify-inputs
python3 build_tensorrt.py
```
