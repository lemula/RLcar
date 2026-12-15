# 延迟轨迹跟踪：训练与验证记录（2026-12-12）

仅用于仿真。项目根目录为 `D:/Database/teacher_car`；算法在 `eth/`，本次结果根目录为 `D:/Database/py_car/track_test_results/eth_v2_1212`。每个独立运行都有单独的子目录。新运行请换输出目录，不要覆盖历史实验。

## 哪个网络负责转向

- **示教控制器** `mentor.py` 仅在初始训练时工作。用真实横向状态、当前执行器时延、15 个已发送转角和已知道路曲率预测误差，输出示范增量。它没有未来随机时延、未来车辆真值或参考轨迹编号输入。
- **教师** 由监督模仿初始化，再在 CarSim 用 PPO 更新。14 维可观测量与 29 维训练期特权量分别进入网络。教师输出用于标注学生访问的状态；绝不叠加到最终评估动作上。
- **学生** 使用 16 个观测帧，每帧 14 维。前三层因果卷积及 GRU 只编码前 15 帧，当前帧直连策略头。每个窗口重新初始化 GRU 隐状态。没有真实时延、真实位姿、场景编号、真值轨迹进度或外接控制器输入。先用教师动作和隐变量蒸馏，再比较闭环多步优化及学生 PPO 微调。框架不属于残差控制。
- **时序** 20 Hz；控制器发送的转角增量上限 5 度/步，累加在上次发送角上再限幅至正负 30 度。时延变化允许保持或跳过命令，因此对实际到达的指令不附加相同的增量约束。两通道分别采样，目标时延每 12 步刷新并防止旧包重放。0000、2727、4848、6868、8989、10-15/10-15 分别对应两通道各 0、2-7、4-8、6-8、8-9、10-15 步。最大一档是每路 0.50–0.75 s，不是总时延 0.75 s。
- **单位** 原始输入依次为横向误差 m、误差率 m/s、航向误差 rad、航向误差率 rad/s、质心侧偏角 rad、横摆率 rad/s、实测纵向速度 m/s、两前轮平均反馈角 deg、上一次本地发送的前轮转角 deg、当前与前方 0.25/0.50/0.75/1.00 s 处曲率 1/m。除本地发送指令外全部随传感器包老化；误差率在施加延迟前按物理采样计算。CarSim 的速度输入是 km/h，转为网络速度时除以 3.6。时间窗从旧到新，复位时重复首帧。
- **归一化** `eth.cli.load` 加载的 Python 学生对已除以 `eth.protocol.SCALE` 的向量推理；`export_student.py` 生成的 TorchScript 接口接受未归一化窗口，内部完成归一化。两个接口不可重复归一化。

## 数据与训练

1. `mentor_test`：轨迹 1–6、36 km/h、无时延与最大时延，12 圈合计 59,675 步，作为示范集而非独立验证集。`mentor_mix`：两档车速、六档时延、随机路段和转向扰动，144 个路段共 68,737 步。一次状态文件写入冲突后校验前 96 份数据并从第 97 份继续。
2. `bc1`、`bc2`：教师模仿 8,000、12,000 次梯度更新，分别加入 60,000、80,000 个合成扰动标签。计数是每阶段使用的数据规模，不应直接相加当作不重复的仿真样本。增加镜像和直线零点约束。`bc_gate`：两条全程路线、两档速度和两档时延的验收。
3. `ppo1`：以上述教师为初值，按第 5 阶段分布直接在 CarSim 交互 49,152 步；PPO 使用原跟踪奖励与冻结初始化策略 KL 惩罚 0.3。轨迹 7 不参与。教师训练结果 94 个已结束路段全部完成。微调前后在相同工况比较，个别工况会变差。`ppo_gate` 开启采集，用于后续训练；`teacher_long` 是单独的大时延教师对照。
4. `student_bc` 用模仿教师初始化，`student1` 切换到冻结的 PPO 教师重新标注；学习率、隐变量权重见清单。学生的预测及教师标签来自同一个决策时刻。`s1_gate` 和 `dag1` 是开发集，后者由学生驾驶并混入 20% 教师控制和采集噪声。不可把带辅助的数据当成独立学生成绩。`student2`（含 `aug1` 批量近似模型样本）和 `student3`（仅 CarSim 采集）是对照分支，不在后面多步分支的权重链上。
5. `multi1`、`multi2`、`balance1`、`balance2`：在可微近似环境内做多步跟踪损失、控制平滑性、动作模仿和隐变量误差的联合优化。此处是通过模拟动态反向传播，不是 PPO 步数，也不是 CarSim 成绩。校准分支使用训练轨迹的零时延数据估计侧偏角和横摆率响应，在部分样本保留随机化简化车辆模型。轨迹 6 已知的困难弯道加权采样。`balance1` 从 `multi2/model_400.pt` 接续，未用最后一次更新自动覆盖。
6. `student_ppo1`：从 `balance1` 独立分支进行 CarSim PPO，49,152 交互步。仅价值网络能用特权量，导出的检查点不含该网络。107 个已结束随机路段中失跟一次。应按相同种子和完整轨迹选择模型，而非仅看训练奖励。

7. `student_ppo2` 从 `balance2/model_300.pt` 开始更小步长的学生 PPO。所有候选检查点在开发集比较。不要从最后写入时间推断选中模型；以最终评估清单、`audit.json` 和导出目录的 `interface.json` 中的 SHA256 为准。

## 复现实验的命令

以下是本次主链与两组学生 PPO 对照的记录，非自动执行的流水线。执行前换用空目录，检查 CarSim 许可、包版本和算力。使用 CPU 的 CarSim 采集与评估不要并发启动。训练按故障诊断分轮进行；如果前一步验证未通过，先停止。随机种子和配置保存在各目录清单里，不承诺跨显卡或跨 PyTorch 版本逐位一致。

```powershell
Set-Location D:/Database/teacher_car
$r = 'D:/Database/py_car/track_test_results/eth_v2_reproduction'
$gpu = 'D:/Anaconda/envs/DRL/python.exe'
python -B -m unittest eth.test_eth eth.test_training
python -B -m eth.cli probe --scenes 1 2 3 4 5 6 --output "$r/probe"
python -B -m eth.drive --rollin mentor --collect --traces --scenes 1 2 3 4 5 6 --speeds 36 --delays 0 5 --seed 32107 --output "$r/mentor_test"
python -B -m eth.drive --rollin mentor --collect --segments 144 --noise 0.16 --seed 35219 --output "$r/mentor_mix"
python -B -m eth.fit teacher --datasets "$r/mentor_test" --output "$r/bc1" --extra 60000 --updates 8000 --lr 0.002 --batch 512
python -B -m eth.fit teacher --datasets "$r/mentor_test" "$r/mentor_mix" --init "$r/bc1/final_model.pt" --output "$r/bc2" --extra 80000 --neutral 0.3 --updates 12000 --lr 0.0008 --batch 768
python -B -m eth.drive --rollin teacher --teacher "$r/bc2/final_model.pt" --scenes 2 6 --delays 0 5 --seed 50501 --output "$r/bc_gate"
python -B -m eth.cli train-teacher --teacher "$r/bc2/final_model.pt" --stage 5 --seed 407 --steps 49152 --rollout 2048 --lr 0.000008 --critic-lr 0.0003 --anchor-kl 0.3 --output "$r/ppo1"
$t = "$r/ppo1/final_model.pt"
python -B -m eth.drive --rollin teacher --teacher $t --scenes 2 6 --delays 0 5 --seed 50501 --collect --label teacher --traces --output "$r/ppo_gate"
& $gpu -B -m eth.fit student --datasets "$r/mentor_test" "$r/mentor_mix" --teacher "$r/bc2/final_model.pt" --device cuda --updates 6000 --lr 0.001 --neutral 0.2 --output "$r/student_bc"
& $gpu -B -m eth.fit student --datasets "$r/mentor_mix" "$r/mentor_test" --teacher $t --device cuda --init "$r/student_bc/final_model.pt" --lr 0.0005 --updates 5000 --latent-weight 0.002 --neutral 0.3 --output "$r/student1"
& $gpu -B -m eth.refine --student "$r/student1/final_model.pt" --teacher $t --output "$r/multi1" --ticks 128 --updates 600 --batch 128 --lr 0.00015 --demo 0.25
& $gpu -B -m eth.refine --student "$r/multi1/final_model.pt" --teacher $t --output "$r/multi2" --ticks 160 --updates 1100 --batch 128 --lr 0.0001 --demo 0.32 --smooth 0.26 --corners --seed 12011
& $gpu -B -m eth.refine --teacher $t --student "$r/multi2/model_400.pt" --output "$r/balance1" --corners --calibrated --ticks 146 --updates 800 --batch 192 --lr 0.00009 --demo 0.15 --smooth 0.22 --seed 17232
python -B -m eth.finetune --student "$r/balance1/final_model.pt" --teacher $t --output "$r/student_ppo1" --steps 49152 --seed 9097 --lr 0.000002 --anchor-kl 0.5
& $gpu -B -m eth.refine --teacher $t --student "$r/balance1/final_model.pt" --output "$r/balance2" --corners --calibrated --ticks 168 --updates 600 --batch 192 --lr 0.00008 --demo 0.18 --smooth 0.75 --seed 55331
python -B -m eth.finetune --student "$r/balance2/model_300.pt" --teacher $t --output "$r/student_ppo2" --steps 32768 --seed 11217 --lr 0.000001 --anchor-kl 0.8 --epochs 3
```

## 评价口径

`eth.drive --rollin student --audit-inputs` 在评估时不传教师；每个 CSV 行使用上一步之后、当前动作之前获得的 14 个归一化输入，其余车辆字段为当前动作执行后的真值。每个工况计算按时间采样的横向 RMSE，汇总取每条完成工况等权平均，不使用长度加权，不把失跟删掉后仍宣称全数成功。超过 6 m 或 60 度即失跟；时间到不算成功，必须到达路径终点容差 0.15 m。该条件不是车道边界，也不是实车安全标准。未建模碰撞。

`eth.audit` 重建每个 16 帧窗口并重放网络，核对实际命令、限幅、通道时序、可从 CSV 复核的传感器值、种子、步数、终点与失跟状态。`eth.report` 只合并相同模型、无重复条件并经过审计的记录。`eth.matrix` 用于一套 84 组完整测试。`eth.screen` 与 `eth.stress` 的近似结果均不能冒充 CarSim 结果。

## 大转角校准与候选筛选

第一套固定学生模型为 `student_ppo2/final_model.pt`，其独立测试目录 `final84` 对应种子 71903。该模型完成 32,768 步 CarSim 学生 PPO，68 个已终止训练路段均为 finish。在轨迹 2、6 的 8 组开发工况（36 km/h，2727、8989、10–15/10–15、0000，种子 57183）中，微调前后的平均 RMSE 分别为 0.245、0.247 m，均完成 8 组；不能断言这一轮 PPO 改善了平均精度。高峰值位置在轨迹 6 急弯，8989 的峰值为 3.945 m。用独立测试的误差重复调参会污染结果，因此以下改进仅用训练路段和开发工况。轨迹 7 不参与生成样本、车辆辨识、近似筛选或 PPO。

**训练用模型。** 用四组历史示范/重标样本中的真值状态及执行队列恢复本步执行指令，对两个速度分别做带正则的状态转移拟合。特征含侧偏角、横摆率、相邻到达角的均值与差值、带符号的分段线性基函数和速率交叉项。对 20 条开发数据，用相同的到达转角序列递推，在真实数据包对应的时刻检查侧偏角与横摆率。36 km/h 的横摆率预测 RMSE 从约 0.0204 降至 0.00648 rad/s；25 km/h 变化小且侧偏角误差稍增，因此多步训练对低速保留原模型。校准参数与验证值见 `response.json`。根据训练轨迹位置差分估计等效纵向偏置约 1.05 m，近似 Xo/Yo 横向速度为 v tan(beta) + 1.05 r；局部投影近似采用与评估器相同的航向加权。它们不是车辆参数的精确测量，也不会修改 CarSim 模板、轮胎模型或测试的路径投影。

**多步学生优化。** `tire1` 单独从 `balance1` 初始化。保持学生结构和输入不变，在已有的多步目标上对每段横向偏差绝对值最大的约 10% 时刻增加权重。既保留教师动作、特征模仿与转角平滑损失，也回传近似动力学下的闭环误差。只有这个辅助阶段使用可微近似模型。主实验奖励仍是 `protocol.RewardWeights`；没有把额外的多步目标算成 PPO。

**模型选择。** `corner_screen` 用训练轨迹 2、4、5、6 上 9 个固定窗口，两档速度、六种时延；无延迟只跑一次。先按失跟窗口数，再参考平均 RMSE、95% 分位峰值、最大偏差和转角增量 RMS 排序。它只用于挑选需要上 CarSim 的候选，不计入完赛率。候选在固定开发工况上实测，优先全部完成，再比较横向误差及转向平滑性。每次整套测试从头至尾只使用一份检查点，不按工况选权重。选定模型还要另换随机种子测试。

```powershell
# 沿用上文 $r、$gpu、$t。dag1 的标签有教师参与，绝不是独立学生评估。
python -B -m eth.drive --rollin student --student "$r/student1/final_model.pt" --teacher $t --collect --label teacher --blend 0.2 --noise 0.035 --segments 96 --delays 4 5 --seed 78201 --output "$r/dag1"
function EvalGate($model, $dir) {
  python -B -m eth.drive --rollin student --student "$r/$model" --audit-inputs --scenes 2 6 --speeds 36 --delays 1 4 5 0 --seed 57183 --output "$r/$dir"
  if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $dir" }
  python -B -m eth.audit "$r/$dir"
}
EvalGate 'balance1/final_model.pt' 'b1check'
EvalGate 'balance2/model_300.pt' 'b2_300_gate'
EvalGate 'student_ppo2/final_model.pt' 'sppo2_gate'
python -B -m eth.drive --rollin student --student "$r/student_ppo1/final_model.pt" --audit-inputs --scenes 2 6 --speeds 36 25 --delays 1 4 5 0 2 3 --seed 57183 --output "$r/sppo1_gate"
python -B -m eth.compare_students "$r/b2_300_gate" "$r/sppo2_gate" --output "$r/student_ppo2_effect"
python -B -m eth.identify --train "$r/mentor_test" "$r/mentor_mix" "$r/ppo_gate" "$r/dag1" --check "$r/b1check" "$r/sppo1_gate" "$r/sppo2_gate" --output "$r/response.json"
& $gpu -B -m eth.refine --teacher $t --student "$r/balance1/final_model.pt" --output "$r/tire1" --corners --calibrated --plant-fit "$r/response.json" --ticks 176 --updates 700 --batch 192 --lr 0.000075 --demo 0.12 --smooth 0.44 --tail-weight 0.65 --seed 62017
```

**核验。** 用 `compare_students` 比较具有相同条件的无辅助学生，在逐步校验共同时间段的两路时延相同后，沿双方实际到达的共同里程以约 0.25 m 间隔插值，计算等距 RMSE。失跟运行不填写整圈 RMSE。共同距离指标不同于按时间采样的整圈 RMSE。用 `excursions` 从实际 X/Y、参考折线和投影里程复算横向误差；将连续 |ey| > 1 m 记为一次偏离，从该段峰值到第一次进入且连续 1 秒维持 |ey| ≤ 0.5 m 的起点记录恢复时间和里程，无恢复则留空。越界比例按样本步数而非工况数统计，这些诊断阈值不是完赛判据。

`final84` 和较早的开发日志保存了全部 14 个网络输入，但另存的传感器真值只能交叉核验其中 12 列；后续独立验证还记录了侧偏角和横摆率真值，可以交叉核验 14 列。审计均从每步记录的输入重建 16 帧窗口，复算网络请求和命令队列。分析代码的这些改动不更改控制器或车辆模型。重复执行旧记录时使用最新审计代码，避免把旧版的审计摘要交给新版汇总器。

## 恢复训练与独立预检（后续实验）

第一套权重在 84 个工况中完成 82 个。失败工况均为轨迹 6、36 km/h、种子 71903/72897，8989 失跟里程 1916.06 m，双通道 10–15 步失跟里程 1906.66 m。这份评估保留在 `final84` 和 `ppo2_results`；该种子下轨迹 6 的失败现已用于诊断，后续重跑不再作为全新种子盲测。

1. `tire1/model_500.pt`：训练总共 700 次更新，选用第 500 次。对照 `regress_initial9` 和 `t500_regress9`（轨迹 2、4、6，36 km/h，最大时延、8989 和 0000，种子 53123/54117），仅蒸馏的 `student1` 完成 5/9，校准后完成 9/9。两版均不加载教师。九个工况各自的共同里程等距 RMSE 都降低；仅对共同完赛的五个工况比较，平均时间采样 RMSE 由 0.1384 降至 0.0523 m。此次对照包括多步优化及校准等多种改动，不能全部归因于 PPO。
2. `student_ppo3`：在第 500 次校准模型上进行学生 PPO，为比较组。保持原有平衡抽样不变，在每两个普通随机训练路段之间插入一个 180 m 路段。先按曲率绝对值三次方选弯道，再向前留出 45–85 m 的进弯距离。普通采样仍覆盖 1–6 号轨迹，附加路段取 5 和 6。
3. `recovery1`：从 `tire1/model_500.pt` 单独分支，未经过 `student_ppo3`。多步近似训练中每批 3/8 替换为不同进弯状态和延迟相位的高曲率路段，覆盖失跟位置的前后；支持左右镜像和小幅尺度扰动，惩罚过大转角和跳过指令后的剧烈到达角变化。余下保留混合采样，未把里程或轨迹编号传给网络。第 200 次更新在 606 个近似压力窗口中没有失跟，后续 300/400/500 次更新均有失跟，故用 200 次的权重做 PPO。
4. `student_ppo4`：从 `recovery1/model_200.pt` 初始化，修改 GAE 的 lambda 为 0.985（默认 0.95，gamma 不变为 0.99），使较晚的 TD 残差仍能影响先前动作。30 步对应的系数从约 0.159 增到 0.470。第三、四轮均分别完成 73,728 步 CarSim 交互，覆盖各自全部 72 种训练组合，163 个已结束随机路段均到达终点。两轮起始权重不同，不是仅改变 GAE 的消融对照。评估时不使用价值网络。
5. `timing1`：同样从 `recovery1/model_200.pt` 初始化的独立探索分支。仅在辅助损失中用参考曲率居中平滑后的近似目标引导到达转角时机。近似系数用已有示范和教师轨迹 5、6 的大角度样本选定，25/36 km/h 分别取 2.9/3.0、限幅 15/17 度。另对批次中 RMSE 较大的 20% 窗口加权。上述角度是训练指导信号，不是输出限幅；两级网络的协议仍是每步 ±5 度、累计 ±30 度。该分支没有向测试策略输入未来状态，也没有改变 CarSim 奖励。

| 模型 | 5 组困难工况平均 RMSE / 峰值 (m) | 8 组预检平均 RMSE / 峰值 (m) |
|---|---:|---:|
| tire1 第 500 次 | 0.484 / 5.171 | 0.236 / 5.520 |
| student_ppo3 | 0.491 / 5.138 | 0.228 / 4.786 |
| recovery1 第 200 次 | 0.378 / 4.407 | 0.202 / 4.466 |
| student_ppo4 | 0.374 / 4.363 | 0.208 / 4.659 |

以上均为 CarSim 完整路线，四份权重各完成 13/13。5 组的速度为 36 km/h、轨迹 6、5 种非零时延、种子 71903；8 组沿用上文 57183 的条件。PPO 不是每组都能改善，恢复训练效果较明显。这些是开发结果，不能与留出集混为一组。

```powershell
# 仍在 D:/Database/teacher_car，沿用上文变量和 EvalGate。
function CheckHard($model, $dir) {
  python -B -m eth.drive --rollin student --student "$r/$model" --audit-inputs --scenes 6 --speeds 36 --delays 5 4 2 1 3 --seed 71903 --output "$r/$dir"
  if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $dir" }
  python -B -m eth.audit "$r/$dir"
}
function CheckNine($model, $dir) {
  python -B -m eth.drive --rollin student --student "$r/$model" --audit-inputs --scenes 2 4 6 --speeds 36 --delays 5 4 0 --seed 53123 --output "$r/$dir"
  if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $dir" }
  python -B -m eth.audit "$r/$dir"
}
CheckNine 'student1/final_model.pt' 'regress_initial9'
CheckNine 'tire1/model_500.pt' 't500_regress9'
python -B -m eth.compare_students "$r/regress_initial9" "$r/t500_regress9" --output "$r/t500_vs_initial"
CheckHard 'tire1/model_500.pt' 't500_hard'
EvalGate 'tire1/model_500.pt' 't500_gate'
python -B -m eth.finetune --student "$r/tire1/model_500.pt" --teacher $t --output "$r/student_ppo3" --steps 73728 --seed 67117 --lr 0.000001 --anchor-kl 0.8 --epochs 3 --focus-corners
& $gpu -B -m eth.refine --teacher $t --student "$r/tire1/model_500.pt" --output "$r/recovery1" --corners --calibrated --plant-fit "$r/response.json" --recovery --ticks 210 --updates 500 --batch 160 --lr 0.00005 --demo 0.12 --smooth 0.47 --tail-weight 0.8 --seed 129781
CheckHard 'student_ppo3/final_model.pt' 'pp3_hard'
EvalGate 'student_ppo3/final_model.pt' 'pp3_gate'
CheckHard 'recovery1/model_200.pt' 'r200_hard'
EvalGate 'recovery1/model_200.pt' 'r200_gate'
python -B -m eth.finetune --student "$r/recovery1/model_200.pt" --teacher $t --output "$r/student_ppo4" --steps 73728 --seed 67117 --lr 0.000001 --anchor-kl 0.8 --epochs 3 --focus-corners --gae-lambda 0.985
CheckHard 'student_ppo4/final_model.pt' 'pp4_hard'
EvalGate 'student_ppo4/final_model.pt' 'pp4_gate'
& $gpu -B -m eth.refine --teacher $t --student "$r/recovery1/model_200.pt" --output "$r/timing1" --corners --calibrated --plant-fit "$r/response.json" --recovery --anticipate --ticks 214 --updates 500 --batch 176 --lr 0.00005 --demo 0.12 --smooth 0.56 --tail-weight 0.8 --seed 75301
python -B -m eth.corner_screen "$r/student_ppo4/final_model.pt" --fit "$r/response.json" --output "$r/pp4_stress.csv" --seed 36403 --repeats 20 --acute
python -B -m eth.corner_screen "$r/student_ppo4/final_model.pt" --fit "$r/response.json" --output "$r/pp4_stress_extra.csv" --seed 370907 --repeats 36 --acute
```

## 第四轮完整验证与额外压力测试

- `pp4_full84`：冻结 `student_ppo4/final_model.pt`，种子 88231 / 89225。轨迹 1–7，各 25/36 km/h，6 档时延各一次，84/84 完成。按工况等权平均横向 RMSE 0.13447 m；除去无时延是 70/70、0.15147 m。轨迹 7 的 12 次平均 0.18076 m。这里的种子是生成传感器、执行器时延序列的两个整数，相同种子在各轨迹重复用来控制对比条件，不是 84 对独立随机序列。
- `pp4_diagnostics`：573,601 步中，绝对横向误差超过 0.5、1、2 m 的比例分别为 2.349%、0.680%、0.097%。最大偏差 4.074 m（轨迹 5，36 km/h，双通道各 10–15 步，里程 3213.6 m）。135 段超过 1 m 的事件，在终点前均能重新连续 1 s 保持在 ±0.5 m 以内。这不保证一直在车道内。发送指令最大变化 3.082 度/步，但延迟队列跳过指令时到达指令可跳变 8.696 度。
- `pp4_release`：导出检查点 SHA-256 为 `71fbb432375eb19ad02b04b65a1885a5a438628d7c9ea5c41285e65acf45844e`。全量 Python 重放对 14 项输入核验；TorchScript 另在 2,332 个抽样窗口对照。脚本检查形状和有穷性，仍由外部仿真循环累加并限幅。
- `pp4_regress9` 对照 `regress_initial9`：同种子完成 9/9 对 5/9。9 个工况的共同里程上，8 个 RMSE 降低；共同完赛的 5 个工况等权平均全程 RMSE 从 0.1384 降到 0.0651 m。
- 开发集 `pp4_challenge`：依据 `pp4_stress_extra.csv` 的近似峰值排序固定前 12 个 195 m 片段，保持起点与双通道随机种子相同，送回 CarSim 并逐步重放。该组都是训练轨迹 6、36 km/h、双通道各 10–15 步。第四轮只完成 11/12，失跟发生在起点约 1779.97 m、种子 370998 / 372034 的片段，横向偏差约 6.23 m。其余完整结果单列；绝不把压力片段计入全程通过率。这组已用于诊断，不能解释为随机失跟概率。

```powershell
# 沿用之前的 $r、$t、$gpu 与 CheckNine。
function EvalGrid($model, $dir, $seed) {
  python -B -m eth.drive --rollin student --student "$r/$model" --audit-inputs --scenes 1 2 3 4 5 6 7 --seed $seed --output "$r/$dir"
  if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $dir" }
  python -B -m eth.audit "$r/$dir"
  if ($LASTEXITCODE -ne 0) { throw "Audit failed: $dir" }
}
function Challenge($model, $dir) {
  python -B -m eth.challenge --student "$r/$model" --ranking "$r/pp4_stress_extra.csv" --output "$r/$dir" --count 12
}
EvalGrid 'student_ppo4/final_model.pt' 'pp4_full84' 88231
python -B -m eth.report "$r/pp4_full84" --output "$r/pp4_results" --full
python -B -m eth.matrix "$r/pp4_results"
python -B -m eth.excursions "$r/pp4_full84" --output "$r/pp4_diagnostics"
python -B -m eth.inspect_lap "$r/pp4_full84" "$r/pp4_diagnostics"
python -B -m eth.export_student "$r/pp4_full84" --require-full --output "$r/pp4_release"
CheckNine 'student_ppo4/final_model.pt' 'pp4_regress9'
python -B -m eth.compare_students "$r/regress_initial9" "$r/pp4_regress9" --output "$r/pp4_vs_initial"
Challenge 'student_ppo4/final_model.pt' 'pp4_challenge'
EvalGrid 'student_ppo4/final_model.pt' 'pp4_paired84' 71903
python -B -m eth.report "$r/pp4_paired84" --output "$r/pp4_paired_results" --full
python -B -m eth.compare_students "$r/final84" "$r/pp4_paired84" --output "$r/pp4_vs_ppo2"
```

### 同工况对照和长片段训练

`pp4_paired84` 重复种子 71903 / 72897，四轮学生完成 84/84，平均整圈 RMSE 为 0.13620 m，峰值 4.43334 m；70 个时延工况平均 RMSE 为 0.15354 m。相较 `final84` 的第二轮学生，共同里程等距比较有 64/84 个工况改善；共同完成的 82 个工况中，平均整圈时间采样 RMSE 从 0.17955 降至 0.12806 m。两个完整矩阵的无时延 14 组是重复的，不能当作 168 种不同条件。本组保留作为同种子对照，不是新种子盲测。

训练分支 `long1` 从第四轮学生初始化。保持学生输入、教师、预瞄时长和原 CarSim 奖励不变。辅助模型每批取 144 个 336 步片段，3/8 为急弯恢复样本，其中约 2/3 从更早的位置切入，其余从较近位置切入。恢复样本在 36 km/h 和最高时延档的抽样概率分别为 90%、70%；最高档中约 70% 使执行时延在弯道附近连续保持在 15 步，传感器目标 13–15 步，目标每 12 步刷新且相位随机。不把时延、轨迹标号、弯道位置或全局里程提供给学生。

| 学生 | 近似模型失跟数 / 1152 | CarSim 压力片段完成 / 12 | CarSim 单片段最大偏差 (m) |
|---|---:|---:|---:|
| 第四轮 | 14 | 11 | 6.230 |
| long1 第 100 次 | 4 | 12 | 5.835 |
| long1 第 200 次 | 7 | 9 | 6.060 |
| long1 第 300 次 | 6 | 11 | 6.043 |

近似筛查用 384 对时延种子、3 个起点、轨迹 6、36 km/h、两路各 10–15 步，不等于 1,152 次整圈。以上 12 个实际片段固定按第四轮排序选出：用于诊断该模型的弱点，存在选择偏差。第 100 次权重完成 `l100_hard` 5/5、`l100_gate` 8/8，但平均 RMSE 为 0.433 和 0.229 m，高于第四轮。尤其 2727 的轨迹 6（36 km/h，71903），从 0.347 升到 0.509 m。修复少数极端片段不表示各时延普遍变好。

并行的两个分支都从 `long1/model_100.pt` 初始化，而非互相续训：

- `joint1`：保留 336 步前向过程，每 112 步截断近似模型反向传播；车辆状态、历史与命令队列的数值不重置。急弯子集中六档时延采样概率调至 4%、22%、19%、12%、13%、30%，36 km/h 比例为 68%。增加转向平滑代价，其他大部分样本仍用常规混合采样。训练中记录的 grad_norm 是裁剪之前的值。不同采样分布的平均训练损失不能直接比较。
- `student_ppo5`：以原始 CarSim 训练奖励和 0.8 的策略锚定 KL 代价做 73,728 步学生 PPO。策略只能使用学生历史，教师的价值网络仅为非对称评论家初始化。

```powershell
& $gpu -B -m eth.refine --teacher $t --student "$r/student_ppo4/final_model.pt" --output "$r/long1" --corners --calibrated --plant-fit "$r/response.json" --recovery --long-approach --ticks 336 --updates 300 --batch 144 --lr 0.000045 --demo 0.12 --smooth 0.46 --tail-weight 1.0 --seed 43853
python -B -m eth.corner_screen "$r/student_ppo4/final_model.pt" "$r/long1/model_100.pt" --fit "$r/response.json" --output "$r/extreme_100.csv" --seed 454207 --repeats 384 --acute --extreme-only
python -B -m eth.corner_screen "$r/long1/model_200.pt" "$r/long1/final_model.pt" --fit "$r/response.json" --output "$r/extreme_200_300.csv" --seed 454207 --repeats 384 --acute --extreme-only
Challenge 'long1/model_100.pt' 'long100_challenge'
Challenge 'long1/model_200.pt' 'long200_challenge'
Challenge 'long1/final_model.pt' 'long300_challenge'
CheckHard 'long1/model_100.pt' 'l100_hard'
EvalGate 'long1/model_100.pt' 'l100_gate'
& $gpu -B -m eth.refine --teacher $t --student "$r/long1/model_100.pt" --output "$r/joint1" --corners --calibrated --plant-fit "$r/response.json" --recovery --long-approach --mixed-lag --backprop-ticks 112 --ticks 336 --updates 400 --batch 160 --lr 0.00005 --demo 0.12 --smooth 0.62 --tail-weight 1.0 --seed 48511
python -B -m eth.finetune --student "$r/long1/model_100.pt" --teacher $t --output "$r/student_ppo5" --steps 73728 --seed 95221 --lr 0.0000007 --anchor-kl 0.8 --epochs 3 --focus-corners --gae-lambda 0.985
```

### 第五轮 PPO 与补充压力集

`student_ppo5` 的 CarSim PPO 完成 73,728 步、36 次更新，覆盖 72 种组合，170 个已终止训练片段均完成。这是训练数据，不是独立整圈。其 SHA-256 为 `d42eb24d67417bffad446c1540fd131dbba687689a24e9b9af73ce5ee5d31a43`。两组预检分别完成 5/5 和 8/8，但平均 RMSE 为 0.436 和 0.238 m，略高于 PPO 前 0.433 和 0.229 m。原来 12 个压力片段全部通过，峰值 5.856 m，接近 6 m 终止线。另与最初的蒸馏学生做 9 组对照：5/9 提升到 9/9，8 组共同里程误差下降，共同完赛的 5 组平均整圈 RMSE 为 0.1384 对 0.0730 m。

新种子 109103 / 110097 的 `pp5_full84` 独立完成 84/84，平均整圈 RMSE 0.14135 m，70 个有时延工况平均 0.15747 m，轨迹 7 平均 0.18710 m。最大绝对误差为 4.122 m，在轨迹 6、36 km/h、双通道各 10–15 步、里程 1905.86 m。整组有 0.778% 的控制步超过 1 m、0.108% 超过 2 m。全量 573,445 步均重放验证：Python 模型增量差值最大约 4.40e-6 度，另将记录的输入乘回归一化尺度，逐窗通过已保存的 TorchScript 核验，最大差值约 2.02e-6 度。后者是离线重放，不等于另跑一圈 CarSim。

对 `pp5_newfreshStress.csv` 按第五轮近似峰值排序，选出另一批 12 个极端片段。其随机序列来源与旧 12 例不同；原来 12 例是按照第四轮筛选。两个集合都偏向各自模型的失效区，绝不能作为随机抽样通过率。该批在 CarSim 中第四轮完成 4/12、第五轮 6/12。新的失跟集中在轨迹 6 约 1902–1906 m。起点不同但速度、时延种子相同的片段经由序号区别，不能只匹配文件名中的工况键。

```powershell
CheckHard 'student_ppo5/final_model.pt' 'pp5_hard'
EvalGate 'student_ppo5/final_model.pt' 'pp5_gate'
CheckNine 'student_ppo5/final_model.pt' 'pp5_regress9'
Challenge 'student_ppo5/final_model.pt' 'pp5_challenge'
python -B -m eth.compare_students "$r/regress_initial9" "$r/pp5_regress9" --output "$r/pp5_vs_initial"
python -B -m eth.compare_students "$r/l100_hard" "$r/pp5_hard" --output "$r/pp5_vs_long_hard"
python -B -m eth.compare_students "$r/l100_gate" "$r/pp5_gate" --output "$r/pp5_vs_long_gate"
EvalGrid 'student_ppo5/final_model.pt' 'pp5_full84' 109103
EvalGrid 'student_ppo5/final_model.pt' 'pp5_paired84' 71903
python -B -m eth.corner_screen "$r/student_ppo5/final_model.pt" --fit "$r/response.json" --output "$r/pp5_newfreshStress.csv" --seed 327191 --repeats 384 --acute --extreme-only
function ChallengeB($model, $dir) {
  python -B -m eth.challenge --student "$r/$model" --ranking "$r/pp5_newfreshStress.csv" --output "$r/$dir" --count 12
}
ChallengeB 'student_ppo4/final_model.pt' 'pp4_newchallenge'
ChallengeB 'student_ppo5/final_model.pt' 'pp5_newchallenge'
function FullReport($dir, $name) {
  python -B -m eth.report "$r/$dir" --output "$r/${name}_results" --full
  python -B -m eth.matrix "$r/${name}_results"
  python -B -m eth.track_sheet "$r/$dir" "$r/${name}_results"
  python -B -m eth.excursions "$r/$dir" --output "$r/${name}_diagnostics"
  python -B -m eth.inspect_lap "$r/$dir" "$r/${name}_diagnostics"
  python -B -m eth.export_student "$r/$dir" --require-full --output "$r/${name}_release" --all-windows
}
FullReport 'pp5_full84' 'pp5'
```

### 大转角补采与学生策略参数校准（2026-12-13）

配对种子 71903 / 72897 的 `pp5_paired84` 也完成 84/84，平均整圈 RMSE 0.15122 m，峰值 4.965 m。对照第四轮的 0.13620 m 与 4.433 m，只有 21/84 组共同里程 RMSE 降低。所以保留第四轮作为常规精度基准。不要把两个不同新种子的平均值相减当作同条件改善幅度。

`stagger1` 是从第五轮开始的 400 次多步优化。在部分急弯样本里，令传感器时延先增加、执行器时延后增加；相对随机化的急弯中心，目标刷新时刻分别落在 [-30, -6) 和 [-13, 10) 步才触发相应设置。后续 `response_search` 采用对角协方差的交叉熵法，在训练用动态近似模型上搜索学生网络的参数。线性变换折入历史分支第一层卷积、当前观测分支和动作输出层；不是外接控制器，也没有增加学生输入。每轮生成新样本，`--mine` 先生成四倍样本，保留一半普通样本，另一半按当前参数模拟峰值筛选困难样本。`--conserve` 加强普通工况的损失和相对初始权重的退化代价。以上参数校准不能计入 PPO 步数。

补采 CarSim 数据 `fit_corner_a/b` 分别为 128 和 96 个片段，共 87,694 步，用于拟合车辆响应。学生驾驶，教师只标注。另用 `fit_corner_check` 的 64 个片段核验，非整圈。训练用模型 `wide.json` 扩展大转角基函数，按到达的转角拟合轮角差值；未更改 CarSim 动力学。25,303 个留出单步转移的轮角 RMSE 从 0.260 降至 0.021 度，其中超过 20 度的 168 个转移从 3.161 降至 0.070 度，横摆率 RMSE 从 0.0425 降至 0.0251 rad/s。但 36 km/h 的 14 条常规序列递推横摆率误差反而从 0.00648 增至 0.00904 rad/s，不能直接用该模型判定通过。用它训练的 `wide_search` 完成 80 轮，未覆盖旧模型。

```powershell
python -B -m eth.report "$r/pp5_paired84" --output "$r/pp5_paired_results" --full
python -B -m eth.compare_students "$r/pp4_paired84" "$r/pp5_paired84" --output "$r/pp5_vs_pp4"
& $gpu -B -m eth.refine --teacher $t --student "$r/student_ppo5/final_model.pt" --output "$r/stagger1" --corners --calibrated --plant-fit "$r/response.json" --recovery --long-approach --staggered --backprop-ticks 160 --ticks 320 --updates 400 --batch 160 --lr 0.000035 --demo 0.10 --smooth 0.55 --tail-weight 1.1 --seed 892723
& $gpu -B -m eth.response_search --student "$r/student_ppo5/final_model.pt" --plant-fit "$r/response.json" --output "$r/response1" --population 20 --batch 96 --updates 60 --seed 734399
& $gpu -B -m eth.response_search --student "$r/response1/model_40.pt" --plant-fit "$r/response.json" --output "$r/response2" --mine --population 24 --batch 108 --updates 80 --seed 889999
& $gpu -B -m eth.response_search --student "$r/stagger1/model_200.pt" --plant-fit "$r/response.json" --output "$r/response3" --mine --population 24 --batch 108 --updates 80 --seed 889999
& $gpu -B -m eth.response_search --student "$r/response3/model_30.pt" --plant-fit "$r/response.json" --output "$r/response4" --mine --conserve --population 24 --batch 120 --updates 100 --seed 972863
python -B -m eth.interpolate --left "$r/response2/model_30.pt" --right "$r/response4/final_model.pt" --output "$r/mid1" --percent 10 25 40 50 60 75 90
python -B -m eth.drive --collect --fit-turns --traces --rollin student --student "$r/response2/model_30.pt" --label teacher --teacher $t --speeds 36 --delays 5 --output "$r/fit_corner_a" --scenes 5 6 --segments 128 --seed 921041 --noise 0.04
python -B -m eth.drive --collect --fit-turns --traces --rollin student --student "$r/student_ppo5/final_model.pt" --label teacher --teacher $t --speeds 36 --delays 5 --output "$r/fit_corner_b" --scenes 6 --segments 96 --seed 732283 --noise 0.025
python -B -m eth.drive --collect --fit-turns --traces --rollin student --student "$r/response3/model_30.pt" --label teacher --teacher $t --speeds 36 --delays 5 --output "$r/fit_corner_check" --scenes 5 6 --segments 64 --seed 611743
python -B -m eth.identify --train "$r/mentor_test" "$r/mentor_mix" "$r/ppo_gate" "$r/dag1" "$r/fit_corner_a" "$r/fit_corner_b" --check "$r/b1check" "$r/sppo1_gate" "$r/sppo2_gate" --wide-steer --baseline "$r/response.json" --hold "$r/fit_corner_check" --output "$r/wide.json"
& $gpu -B -m eth.response_search --student "$r/response2/model_30.pt" --plant-fit "$r/wide.json" --output "$r/wide_search" --mine --conserve --population 24 --batch 108 --updates 80 --seed 679201
```

### 固定学生的三组压力片段和整圈复核

`response2/model_70.pt`（下称 R270，SHA-256 `207ba9532d46783f0003501b641af73698e8026c6349ac436bcc0b56052f69c2`）来自第五轮学生经过两轮参数校准，与 `wide_search` 是不同分支。R270 的末尾数字代表第二轮搜索的第 70 次更新，不是 270 步 PPO。保留同样的 1 s 预瞄，不接教师、真值时延或控制器。

- A、B 按前述第四、第五轮各自近似模型峰值排序，已用于选模。C 是固定 R270 之后，用新种子 564113、三个起点、每个起点 384 对时延，在 `wide.json` 下按 R270 预测峰值选出的前 12 组。所有压力片段均为轨迹 6，36 km/h、双通道各 10–15 步，参考长度约 195 m。新的筛查结果 1,152 个近似片段均未失跟，不能代替 CarSim。
- 表中每格是 12 段中的完成数。每一组内比较用同一起点和时延序列，在共同的控制步范围核对两路实际时延。36 个条件中有一对时延种子用于两个不同起点，不能当作 36 个独立随机样本。组间筛选依据不同，不用于估计道路失跟概率。表格见结果目录 `stress36.csv`；失跟行的峰值仅统计到终止为止。

| 学生 | A | B | C | 轨迹 6、36 km/h 五档有时延整圈平均 RMSE (m)，种子 71903 |
|---|---:|---:|---:|---:|
| 第四轮 | 11 | 4 | 5 | 0.37396 |
| 第五轮 | 12 | 6 | 6 | 0.43618 |
| response2 第 30 次 | 12 | 11 | 未测 | 0.41834 |
| wide_search 第 50 次 | 12 | 11 | 未测 | 未测 |
| R270 | 12 | 12 | 11 | 0.43492 |

R270 在 B 组的最坏偏差已经达到 5.988 m。C 组第 6 例（568988 / 572232，起点 1779.97 m）约在全局里程 1906.46 m 因横向偏差 6.021 m 失跟；近似模型只预测到 5.502 m。该例第五轮可以完成，第四轮未完成。片段时刻 11.40 s，传感器和执行器分别延迟 15 和 13 步，刚发送的指令为 -23.53 度，到达指令仍为 +1.56 度。13.20 s 的决策所用延迟横向误差为 3.56 m，步后真值已为 6.02 m。整段最大发送角幅值约 24.13 度，最大发送增量约 3.43 度，均未触及指令限幅。说明时序错位值得重点排查，不能仅据一次失跟认定因果，也没有放宽终止阈值。

```powershell
function ChallengeAB($model, $name) {
  Challenge $model "${name}_challenge"
  ChallengeB $model "${name}_newchallenge"
}
ChallengeAB 'response2/model_30.pt' 'r230'
ChallengeAB 'response3/model_30.pt' 'r330'
ChallengeAB 'response4/final_model.pt' 'r4'
ChallengeAB 'wide_search/model_50.pt' 'ws50'
ChallengeAB 'response2/model_70.pt' 'r270'
CheckHard 'response2/model_30.pt' 'r230_hard'
CheckHard 'response2/model_70.pt' 'r270_hard'
& $gpu -B -m eth.corner_screen "$r/response2/model_70.pt" --fit "$r/wide.json" --output "$r/r270_indStress.csv" --seed 564113 --repeats 384 --acute --extreme-only --device cuda
function ChallengeC($model, $name) {
  python -B -m eth.challenge --student "$r/$model" --ranking "$r/r270_indStress.csv" --output "$r/${name}_indchallenge" --count 12
}
ChallengeC 'response2/model_70.pt' 'r270'
ChallengeC 'student_ppo4/final_model.pt' 'pp4'
ChallengeC 'student_ppo5/final_model.pt' 'pp5'
python -B -m eth.drive --rollin student --audit-inputs --student "$r/response2/model_70.pt" --output "$r/r270_max14" --scenes 1 2 3 4 5 6 7 --speeds 25 36 --delays 5 --seed 71903
python -B -m eth.audit "$r/r270_max14"
```

### 最大时延整圈对照

同种子 71903 / 72897，固定两通道各 10–15 步，七条轨迹两档车速。第四、第五轮取自配对矩阵的最大时延子集，R270 为单独运行的 `r270_max14`。以下均为各工况等权平均的全程横向 RMSE，单位 m。

| 学生 | 完成 | 25 km/h | 36 km/h | 合计 | 最大绝对误差 (m) |
|---|---:|---:|---:|---:|---:|
| 第四轮 | 14/14 | 0.11025 | 0.25779 | 0.18402 | 4.363 |
| 第五轮 | 14/14 | 0.11501 | 0.27678 | 0.19590 | 4.413 |
| R270 | 14/14 | 0.12361 | 0.32882 | 0.22621 | 4.690 |

按 `eth.compare_students.prepare` 核对清单和权重，按 case 配对；`shared` 核对共同时间内的延迟序列，再沿共同里程等距采样。R270 相对第四轮仅 3/14 组共同里程 RMSE 更低，相对第五轮也只有 3/14。见结果目录 `max14.csv`。R270 最大时延整圈合计 95,669 步，14 列输入全量审计，动作重放最大差 3.17e-6 度。轨迹 6、36 km/h、最大时延与前述五档整圈复核重叠，两个集合共 18 个不同工况，不能合计为 19 个新工况。未做 R270 的 84 工况矩阵。

**选用结论：** 保留第四轮为常规仿真基准，R270 只作为极端工况研究权重。在所测 36 km/h 的最大时延条件下，R270 的 7 条轨迹整圈 RMSE 均高于第四轮。没有使用测试成绩在线切换模型，未改动延迟范围、终止条件、学生历史长度或预瞄时长。
