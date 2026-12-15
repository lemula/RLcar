# AGX 98 kg 带姿态预测的 Pure Pursuit＋TCM 200k

四个 Unity AGX 实例合计采样 200,000 步。网络从随机权重开始，使用零时延数据标定的稀疏奖励。
导出日期为 2026-12-07，目录后缀为 `_127`。

- `final_model.pt` 与 [RLtruck 原始 SAC 检查点](/home/zhaoshuai/workspace/RLtruck/Results/nn_model/tcm_200k_agx98kg_pursuit_sparse_no_teacher_4env/final_model.pt) 的 SHA-256 一致。
- `actor.pt` 可由 RLcar 的 `ResidualPolicy` 直接加载。 `actor.onnx` 为 FP32、opset 16，输入 `obs` 形状为 `[1,264]`，输出 `action` 形状为 `[1,1]`。
- `deployment_config.json` 保存控制基座、观测归一化、转向限幅和权重来源。

部署使用带姿态预测的 Pure Pursuit计算基础转角，Actor 输出归一化转向残差。Pure Pursuit 使用 0.65 m 路径弧长前视距离和 0.63 m 等效轴距。观测历史仍按 0.50 m 预瞄距离计算误差。
按训练配置将残差乘以 6°，每个 50 ms 控制步限变化 1.25°，再与基础转角相加并将总转角限制在 ±0.4 rad。

通过 36 个 AGX 工况的 1152 个回放输入和 65 个合成输入验证 PyTorch 与 ONNX。
验证细节见 `onnx_export.json`。 [原评估归档](/home/zhaoshuai/workspace/RLtruck/Results/eval/evaluation_agx98kg_pursuit_sparse_200k_4env/delay_summary.json)

在 RLcar 根目录运行加载示例。

```bash
python3 example_inference.py --model-dir /home/zhaoshuai/workspace/RLcar/residual_RL/models/agx_200k_pure_pursuit_no_teacher_127
```

TensorRT 校验样本和构建脚本已随包保存。FP32 引擎可在目标 Jetson 的模型目录生成。

```bash
python3 build_tensorrt.py --verify-inputs
python3 build_tensorrt.py
```
