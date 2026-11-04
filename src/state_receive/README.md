# state_receive

LuMo 动捕接收 ROS 2 功能包。接收、坐标转换、后轴速度估计和有效性检查集中在本包；独立启动不会启动轨迹控制或串口。

## 文件

- `state_receive/mocap_pose_adapter.py`：ROS 节点。
- `state_receive/mocap_state.py`：帧校验、后轴变换和速度估计。
- `state_receive/sdk/`：包内 SDK、protobuf 定义和生成代码；SDK Python 导入改为相对导入。
- `config/state_receive.yaml`：定位配置。
- `launch/state_receive.launch.py`：独立启动入口。
- `test/`：由跟踪包迁入的状态处理测试。

不再需要 `sdk_directory` 参数或工作区根目录的 SDK 搜索路径。原始 SDK 和示例在工作区 `.migration/state_receive_package_20261021_98eb/original_state_receive` 备份。

## 构建和独立启动

```bash
cd /home/orin24/RLcar
source ./setup_env.sh
colcon build --symlink-install --packages-up-to truck_path_tracking
source ./setup_env.sh
ros2 launch state_receive state_receive.launch.py
```

也可直接运行节点并传入配置：

```bash
ros2 run state_receive state_receive_node --ros-args \
  --params-file /home/orin24/RLcar/src/state_receive/config/state_receive.yaml
```

参数文件仍使用节点键 `mocap_pose_adapter`。`state_receive_node` 和 `mocap_pose_adapter` 两个可执行名称指向同一个接收实现；选择一个入口运行即可。

可用启动参数：`params_file`、`mocap_ip`、`rigid_body_id`、`rigid_body_name`。未显式指定的启动参数继承 YAML；显式 CLI 覆盖 YAML。若帧内多个刚体，应指定实际 ID 或名称。只有单个刚体时会自动锁定 ID，后续不切换到其他对象。

## 接口和约定

输出：`/vehicle/odometry`、`/vehicle/estimated_speed`、`/vehicle/localization_valid`、`/mocap/rigid_body_pose`、`/mocap/status`，以及可配置的 TF。

2026-10-30 当前配置为服务器 `192.168.2.5:6868`、刚体 `truck`（ID 3）；仅订阅服务端已开始广播的数据，不发送广播设置、录制或评估请求。输入位置单位 mm、Z 向上；配置假定刚体 X 向前，转换到 `mocap_world -> rear_axle`。后轴偏移仍沿用 `[-0.7, 0, 0] m`。本次实车前进时局部 X 位移为负，刚体前向轴和后轴外参必须重新实测，不能把该假设当成已标定结果。

速度使用后轴位置的短窗口拟合，静止也应正常发布接近零的速度。

现场原始 `TimeStamp` 约每秒才递增一次，不适合逐帧检查。配置现显式选择
`source_timestamp_field: uCameraSyncTime`、`source_timestamp_scale: 0.000001`，
使用相机同步时间的相对变化进行逐帧检查和速度拟合。2026-10-28 的
466 帧只读采样中，该字段连续递增，中位间隔为 8336 微秒。

`source_timestamp_is_unix: false` 保持不变：现场 Jetson 与服务端时钟
存在偏差，ROS Odometry 时间戳仍使用本地接收时间；这些数据不能直接
用来证明绝对端到端延迟。`/mocap/status` 保留原始 `source_timestamp`
（TimeStamp），新增所选字段、比例和 `selected_source_timestamp`，便于排查。

可选字段仅为 TimeStamp、uCameraSyncTime、uBroadcastTime。选中字段缺失、
冻结或倒退仍报错，不静默切换时钟。重复/倒序帧、断流、跟踪丢失和位置
跳变等检查保留，不重复发布缓存 odometry。类和节点的未配置参数默认值
仍为 TimeStamp，以兼容原有调用；实际启动需加载本包 YAML。

工作区私有依赖保持为 pyzmq 26.4.0、protobuf 3.20.3，通过 `setup_env.sh` 加载；后者用于兼容旧版供应商 protobuf 生成代码。

## 与跟踪包协作

`truck_path_tracking` 已声明依赖本包，其跟踪启动文件会启动本包的接收节点。默认定位参数来自本包配置，可通过 `state_params_file:=...` 替换；原 `params_file` 中的接收参数仍可作为兼容覆盖，显式 CLI 优先级最高。

不要同时启动独立接收入口和包含接收节点的整套跟踪入口，以免同一状态话题出现两个发布者。


## 启动局部坐标（2026-10-28）

默认 YAML 开启 `local_frame_enabled`。原 `/vehicle/odometry` 保持动捕世界
坐标；新增 `/vehicle/local_odometry` 和 `/vehicle/localization_valid_local`。
首次速度估计就绪的有效后轴位置和航向被锁为原点，局部首帧为 xyz=0、
yaw=0；X 沿初始车头，Y 向左，Z 为相对启动高度。后续平移及旋转转换，
twist 已在后轴车体系中，因此不再次旋转。

请停车后启动。起点取首个有效后轴状态，不是网络连接时刻，也不是刚体
原点。定位短暂丢失后保留原点，只使有效性变为 false；恢复后重新预热
速度估计，不自动归零。没有运行时重置服务；重新归零需先禁用跟踪、
停车，再重启接收节点。

```bash
ros2 launch state_receive state_receive.launch.py
ros2 topic echo /vehicle/local_odometry --once
ros2 topic echo /vehicle/local_origin --once --field data
```

每次启动的 `session_id` 唯一，局部里程计的实际 `header.frame_id` 为
`tracking_local__<session_id>`，使每条状态自身绑定本次原点。不能只依据
两个不同 topic 的到达顺序推断原点。`/vehicle/local_origin` 为可靠持久
保留的 String JSON，包含版本、世界/逻辑局部/会话坐标名、xyz、yaw、
session_id 和首帧时间戳（stamp_ns）。原点消息仅锁定时发送一次。

TF 保留动态 `mocap_world -> rear_axle`，增加两个相同位姿的静态子坐标：
`mocap_world -> tracking_local`（显示别名）及
`mocap_world -> tracking_local__<session_id>`（状态/参考路径实际坐标）。
不发布第二条指向 rear_axle 的父变换。局部 Odometry 的 child_frame_id
仍为 rear_axle，TF 可经世界坐标连接到对应会话。

参数集中在 state_receive.yaml：local_frame_enabled、local_frame_id、
local_odom_topic、local_valid_topic、local_origin_topic。关闭该功能只保留
原世界输出；若仍使用默认局部 PID，其会等待局部输入并保持零输出。

裸 `ros2 run state_receive state_receive_node` 的类参数默认不开局部功能；
请使用 launch，或显式加载本包 YAML。不要同时运行两个接收节点。
动捕世界原点仍由动捕软件定义，原后轴偏移/实际转角等标定状态不变。
