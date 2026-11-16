# 最近有效定位超时门控（2026-11-10）

## 行为

安全监督、纯跟踪和PID改为记录“最近一次收到true的时间”：

- 尚未收到过true：不能使能/输出有效控制。
- 收到false：保留诊断中的false，但不刷新最近有效时间，也不立即清空控制器中的既有合法位姿。
- 距最近true不超过0.25秒：可继续使用仍满足其他检查的位姿；不外推、不重写里程计时间戳。
- 超过0.25秒没有新的true：停止；持续false消息不能延长该期限。
- 安全监督停止后，即使true恢复也保持禁用，必须单独人工使能。
- 安全监督在活动状态收到间隔超过期限的下一条true时，也先锁停，防止定时器尚未来得及运行而漏掉长中断。

检查是ROS回调和周期定时器驱动的，正常50Hz安全周期约20ms；
0.25秒是判定阈值，不是硬实时停车时间保证。上位机零指令也不等于车辆物理制动/停稳。

## 参数

以下节点各有独立参数，单位秒：

```yaml
localization_valid_timeout: 0.25
```

配置位置：

- `/home/orin24/RLcar/src/truck_path_tracking/config/pure_pursuit_lane_change.yaml`：
  `pure_pursuit_controller`、`tracking_safety_supervisor`。
- `/home/orin24/RLcar/src/truck_path_tracking/config/tracking.yaml`：同上。
- `/home/orin24/RLcar/src/py_car_pid_tracking/config/pid_tracking.yaml`：
  `pid_tracking_controller`、`tracking_safety_supervisor`。
- `/home/orin24/RLcar/src/py_car_pid_tracking/config/pid_tracking_world.yaml`：PID节点；安全层继承所选执行配置。

节点默认值也是0.25；组合启动入口如覆盖参数，以实际节点参数为准。
参数在启动时读取，修改YAML后需要在车辆停止状态重启相应入口才能生效。
`pose_timeout`仍独立检查里程计及消息更新，不应为扩大本门控而放宽它。

## 保留的检查

里程计接收/源时间戳年龄、坐标系、四元数、非有限数、原点会话、路径/航向偏差、
实测车速、转角反馈、STM32连接/固件、控制指令超时、急停及终点门控保持原逻辑。
因此，若里程计自身错误，仍可在0.25秒有效定位窗口内立即停止。
接收器仍如实发布false；没有在接收端伪造定位有效状态。
时延包自身的状态/缓冲门控未作修改；本次不承诺时延组合可容忍所有短暂失效。

## 诊断

`/tracking/safety_status`、`/tracking/controller_status`、`/pid_tracking/status`
新增/包含：

- `localization_valid`：最新收到的实际布尔标志。
- `localization_true_age_s`：距最近true的时间；从未收到时为null。
- `localization_valid_timeout_s`：本节点使用的期限。

窗口内可出现`localization_valid=false`但控制仍有效，这是本次选择的有界容忍行为。
到期原因是`localization valid-state timeout`；从未收到true时为`no valid localization received`。
日志中的首个自动停因仍由安全监督锁存。

## 部署和验证

源文件：安全监督、纯跟踪和PID各自的Python节点；PID派生节点继承其门控。
本轮不修改车辆几何、PID增益、转角上限、固定油门或STM32固件。
备份位于 `/home/orin24/RLcar/.migration/localization_true_timeout_20261110/before.tar.gz`。
本地工作和测试产物位于 `D:/Database/truck/test_results/localization_true_timeout_20261110/`。

验证须覆盖：初始false、26ms失效恢复、连续false超过0.25秒、完全断流、迟到true、
超时后不自动恢复、位姿错误/超时与反馈失效仍停止、路径重载清除有效定位历史。
测试不接真实串口，不自动解除急停或使能车辆。

修改前已有配置测试失败：PID的安全层转角上限0.35rad与20度的精确弧度不相等。
本次保留原有转角配置；该失败不能算作本次新增定位逻辑的回归。
