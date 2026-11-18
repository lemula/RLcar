# RLcar：实车实验用强化学习推理模块

从 `/home/zhaoshuai/workspace/rrl_car` 提取已训练网络、权重和历史观测处理，供后续实车程序调用。当前只整理强化学习推理部分，不包含车辆控制器、时延队列、时延估计、车辆通信、ROS 节点或仿真环境。

默认模型为源项目 README 和最终评估记录选定的 **`history11_anchor_30k_r4`**。它仍是残差模型；本次没有将其改成直接输出车辆最终转角的策略。训练阶段的预测教师和冻结参考策略均不参与部署。

## 文件

```text
RLcar/
├── README.md
├── requirements.txt
├── example_inference.py             # 离线调用示例，无车辆连接
├── deployment_manifest.json         # 源文件、权重哈希及提取说明
├── validation_report.json           # 与原模型的数值一致性核验
└── residual_RL/
    ├── __init__.py
    ├── TCM.py                       # 原网络模块，原样复制
    ├── networks.py                  # 原 Actor/骨干，去除训练专用部分
    ├── observations.py              # 仅保留 11 维历史输入，接口统一 SI 单位
    ├── inference.py                 # 确定性 Actor 推理
    └── models/history11_anchor_30k_r4/
        ├── actor.pt                 # 仅 Actor 权重，张量与源权重逐项相同
        └── deployment_config.json   # 网络结构、输入输出约定、来源
```

源目录保持原样。Critic、优化器、回放、训练环境、教师、旧模型、训练日志和对照绘图没有迁入。

## 运行示例

使用 Python 3.10 或更高版本。新环境安装依赖：

```bash
cd /home/zhaoshuai/workspace/RLcar
python3 -m pip install -r requirements.txt
python3 example_inference.py
```

本机已有的环境可以直接运行：

```bash
cd /home/zhaoshuai/workspace/RLcar
/home/zhaoshuai/app/miniconda3/envs/rlcar/bin/python example_inference.py
```

示例仅输入一组虚构数据，检查加载和推理。默认 CPU；可加 `--device cuda` 使用可用 GPU。核验环境为 PyTorch 2.9.1、NumPy 2.5.4，依赖文件给出最低接口要求，其他版本尚未逐一验证。运行时只需要 NumPy、PyTorch，无 Gazebo、ROS、Matplotlib 依赖。

## 输入约定

每周期 11 维，24 帧按从旧到新展平为 **264 维 float32**。训练周期为 **0.05 s / 20 Hz**，24 帧覆盖 1.15 s。变化量是相邻控制周期之差，不除以时间；首帧变化量为零，首帧重复 24 次初始化历史。开始新实验时调用 `history.reset()`。

`ObservationHistory.step()` 接收未归一化的物理量，内部仅归一化一次：

| 顺序 | 特征 | 物理单位 | 归一化除数 |
| --- | --- | --- | --- |
| 1 | 航向误差 | rad | 0.3 |
| 2 | 航向误差变化量，折返至 [-π, π) | rad | 0.03 |
| 3 | 预瞄横向误差 | m | 0.3 |
| 4 | 预瞄横向误差变化量 | m | 0.03 |
| 5 | 参考轨迹曲率 | m⁻¹ | 1.0 |
| 6 | 上一步发送的总转角 | rad | 0.4 |
| 7 | 发送总转角变化量 | rad | 0.1 |
| 8 | 上一步残差 | rad | 0.4 |
| 9 | 可获得的车速 | m/s | 0.5 |
| 10 | 可获得的横摆角速度 | rad/s | 0.5 |
| 11 | 当前基础转向输出 | rad | 0.4 |

角度接口相较源项目明确统一为 **rad**。源代码的发送转角、残差和基础转角曾以度传入、内部转弧度；迁移后调用者直接提供弧度。训练的输入语义、顺序和归一化不变，不增加时延、时间戳或增益输入。

第 6 项是上一周期实际发送的总转角指令，不是执行器反馈角；第 8 项是上一周期经残差幅值/变化率约束后、总转角裁剪前的残差，不是本周期网络原始输出，也不是总转角减基础转角后的等效残差。第 11 项由外部程序提供，本包不计算基础控制器；已有权重需要这一项，不能因未迁入控制器而将其长期置零。

原误差符号：航向误差为 `wrap(vehicle_yaw - reference_yaw)`；预瞄横向误差为 `-(preview_x-ref_x)*sin(ref_yaw) + (preview_y-ref_y)*cos(ref_yaw)`，参考航向左侧为正。训练使用的预瞄距离为 0.5 m；这里仅接收外部已计算的误差，不实现轨迹匹配。

## Python 调用

```python
from residual_RL import ObservationHistory, ResidualPolicy

policy = ResidualPolicy()             # 默认随包权重，确定性推理
history = ObservationHistory(policy.window_len)

# 以下是接口演示值；真实输入来自外部数据采集与基础控制程序。
observation = history.step(
    heading_error_rad=0.02,
    preview_error_m=0.03,
    reference_curvature_per_m=0.0,
    sent_control_rad=0.0,
    previous_residual_rad=0.0,
    speed_mps=0.45,
    yaw_rate_radps=0.0,
    base_command_rad=0.0,
)
normalized_target = policy.predict(observation)
```

如果外部已生成归一化后的 264 维历史，可以直接调用 `policy.predict(observation)`；不要再次除以归一化系数。`predict()` 每次重算完整历史，网络的 GRU 隐状态不跨调用保存。

## 输出约定与后续接入边界

输出是 `tanh(actor_mean)`，范围 **[-1, 1] 的目标残差**，不是弧度、角度或最终转角。例如 `0.5` 对应原训练配置下的目标残差 `10°`。

原训练配置的输出映射参考：目标残差 ±20°，残差每周期最多变化 2.5°，与基础转向相加后总转角限制为 ±22.918°。这些仅记录在配置中；本包不执行映射、限幅、变化率限制或转角合成，留给后续实车控制层实现。当前权重不能直接当作最终转角模型使用。

本次核验针对权重提取、输入构造和原 Actor 输出的一致性；没有连接实车或验证实际车辆跟踪效果。源模型的仿真训练车速为 0.45 m/s。

## 提取核验结果

Actor 的 44 个权重张量与源模型逐项完全一致。使用原主评估的 24 组日志重建 17875 帧历史，并补充 128 帧航向折返数据；选取 1664 个历史输入比较后，输入归一化与原 Actor 输出差异均为 0。与原日志记录的动作最大差异约为 `3.87e-7`。

另已通过独立目录运行、非有限输入拒绝和权重校验检查；详细结果见 `validation_report.json`。
