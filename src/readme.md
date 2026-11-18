三层安全限幅
/home/orin24/RLcar/src/py_car_pid_tracking/config/pid_tracking.yaml
配置位置	参数	当前值
第 14 行，`pid_tracking_controller.ros__parameters`	steer_limit_deg	10.0，度
第 69 行，`tracking_safety_supervisor.ros__parameters`	max_steering_angle	0.5，rad
第 107 行，`stm32_serial_bridge.ros__parameters`	max_steering_deg	10.0，度

/home/orin24/RLcar/src/truck_path_tracking/truck_path_tracking/pure_pursuit_controller.py
层级	  配置行号	  参数	                        限制
纯跟踪控制器	10	max_steering_angle: 0.52	约 ±29.79°
安全监督节点	53	max_steering_angle: 0.52	约 ±29.79°
串口桥	       101	max_steering_deg: 20.0	    ±20°

修改参数 localization_valid_timeout，单位为秒。需要同时修改控制器和安全监督两处。
/home/orin24/RLcar/src/truck_path_tracking/config/pure_pursuit_lane_change.yaml
第 23、54 行



车辆运行前检查state_receive/config，是接收位姿的配置
检查项目	                数据来源	                                         检查内容及门限
定位有效性	    /vehicle/localization_valid	必须为 true；              收到一次 false 就立即停止；有效标志超过 0.25 s 未更新也不通过
车辆位姿与速度	/vehicle/odometry	                                   检查坐标系为 mocap_world、车辆参考点为 rear_axle；检查时间戳、有限数值及四元数；里程计超过 0.25 s 未更新则停止
实际车速	   里程计中的平面速度	                                    sqrt(vx² + vy²) 超过 1.0 m/s 则停止
控制指令	    /tracking/raw_steering_angle、`/tracking/raw_speed`	   必须持续更新，超过 0.25 s 未收到则停止；拒绝 NaN、无穷大
控制器有效性	/tracking/controller_valid	                            必须为 true，并在 0.25 s 内持续更新
实测转角	  /vehicle/steering_angle、`/vehicle/steering_angle_valid`	反馈有效、数值有限、绝对值不超过 35°；角度及有效标志超过 0.35 s 未更新则停止
STM32 连接	  /truck/stm32_connected	                                 必须连接，连接状态超过 0.25 s 未更新则停止
STM32 固件	  /truck/stm32_status	                                    固件标识必须匹配 cmd-zgt6-tft-adc-4；状态超过 0.35 s 未更新则停止
急停	       软件急停服务、`/truck/emergency_stop`	                 急停触发后停止；标准入口还要求外部急停心跳新鲜
到达终点	   /tracking/goal_reached	                                 收到 true 后停止并锁存终点状态