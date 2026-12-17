# AGX 卡车 V3 横向控制器

## 快速验证

解压后进入包含 network.ts 的目录，执行 `python self_test.py`。自检使用两档速度的合成观测，验证文件完整性、模型加载、转角限幅与融合计算。推理只依赖 Python、NumPy 和 PyTorch，CPU 即可运行。无需 Unity 或原训练项目即可自检。

network.ts 是用于推理的 TorchScript 模型，与 hybrid.py、guide.py、policy.py 配套使用。policy.pt 是保留的权重检查点。selection.json 和 verification.json 记录原模型选择与仿真回放结果。

## 仿真接口

下面示例从解压后的控制器目录运行。每次复位创建一个 Driver。ref 包含原始参考路线的严格递增里程 s（从零开始，单位 m）和有符号曲率 curvature（1/m），均为一维 NumPy 数组。输入包由外部实时提供。

```python
import torch, sys
from pathlib import Path
folder = Path.cwd()
sys.path.insert(0, str(folder))
from hybrid import Driver
torch.set_num_threads(1)
net = torch.jit.load(str(folder / "network.ts"), map_location="cpu").eval()
ctrl = Driver(net, ref, 0.45)  # 另一档为 0.75
# 每 50 ms 输入一个已收到的同步传感器包
du_deg, info = ctrl.act((s_m, ey_m, heading_error_rad, yaw_rate_radps, wheel_deg, speed_mps))
angle_deg = info["fused_deg"]
```

按原参考线进行后轴投影，航向权重 0.30，左侧为正，航向误差为车身航向减参考航向。每步只传一次数据，保持既有通信时延。绝对转角接口使用 angle_deg，增量接口使用 du_deg，两者选一。纵向速度仍由原控制器负责。实际发送角限幅 ±0.4 rad，每步变化最多 5°。上层不需要真实时延或未延迟的车身信息。

## 控制结构

1. 保留入弯规划器。ETH 和 MPC 都用规划后的参考线。MPC 采用固定速度线性模型、48 步预测、二次目标和首步约束。网络内存有消元后的首步增益。
2. V2 用 11 个固定比例的未来累计代价训练门控。训练比较 30 步与 72 步教师。开发集选中 long_160 校准版。V3 使用这组门控权重和两版 ETH 参数，保持两份独立循环状态，共享唯一的实际发送历史。在 V2 的反馈分支出现大时延退化后，V3 增加了一个连续插值系数。V3 未再次做梯度训练。
3. 令 α 为门控预测的 MPC 比例，ρ = α²/(α² + τ²)。ETH 输出为 (1−ρ) × V1 ETH + ρ × V2 ETH，最终输出为 (1−α) × ETH + α × MPC。开发集比较 τ 取 0.07、0.15、0.30，选用 0.30。α 是混合权重，未经过时延或置信概率标定。使用 α 限制 ETH 更新幅度属于本次的工程假设。
4. info 中的 alpha 为 α，eth_update_fraction 为 ρ。mpc_deg、eth_deg、fused_deg 分别为两路候选和融合后的指令。mode='eth' 只取消 MPC 对最终输出的直接加权，仍由神经网络计算 ρ，因此和 V1 ETH 单独运行有区别。
5. 已验证环境为 Unity AGX，两档固定速度，起点静止复位。未验证其他速度、移动接管或实车。单段规划长度约 84 m 以内。旧版网络加载器与本包不通用。


## 使用范围

仅在仿真中验证。原入弯规划器对独立求解的左右镜像弯道存在数值差异。纵向速度控制和参考线投影由调用方提供。
