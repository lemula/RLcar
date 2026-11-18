"""Gate and rate-limit raw tracking commands before they reach the STM32."""

import json
import math

from state_receive.pipeline_diagnostics import attach_trace, close_trace, trace_event

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy._rclpy_pybind11 import RCLError
from std_msgs.msg import Bool, Float32, String
from std_srvs.srv import SetBool

from .path_utils import clamp


class SafetySupervisor(Node):
    def __init__(self) -> None:
        super().__init__("tracking_safety_supervisor")

        self.declare_parameter(
            "raw_steering_topic", "/tracking/raw_steering_angle"
        )
        self.declare_parameter("raw_speed_topic", "/tracking/raw_speed")
        self.declare_parameter(
            "controller_valid_topic", "/tracking/controller_valid"
        )
        self.declare_parameter("odom_topic", "/vehicle/odometry")
        self.declare_parameter("emergency_stop_topic", "/truck/emergency_stop")
        self.declare_parameter(
            "output_steering_topic", "/truck/cmd_steering_angle"
        )
        self.declare_parameter("output_speed_topic", "/truck/cmd_speed")
        self.declare_parameter("start_enabled", False)
        self.declare_parameter("require_emergency_topic", False)
        self.declare_parameter("require_localization_valid", True)
        self.declare_parameter(
            "localization_valid_topic", "/vehicle/localization_valid")
        self.declare_parameter("expected_frame_id", "mocap_world")
        self.declare_parameter("command_timeout", 0.25)
        self.declare_parameter("pose_timeout", 0.30)
        self.declare_parameter("localization_valid_timeout", 0.25)
        self.declare_parameter("max_steering_angle", 0.45)
        self.declare_parameter("max_speed", 0.55)
        self.declare_parameter("max_acceleration", 0.30)
        self.declare_parameter("max_deceleration", 0.80)
        self.declare_parameter("max_steering_rate", 0.40)
        self.declare_parameter("publish_rate", 50.0)
        for key,default in {
            'emergency_timeout':0.25,'require_steering_feedback':False,
            'steering_feedback_topic':'/vehicle/steering_angle',
            'steering_feedback_valid_topic':'/vehicle/steering_angle_valid',
            'feedback_timeout':0.35,'max_feedback_abs_angle':math.radians(35.),
            'required_firmware_id':'','firmware_status_topic':'/truck/stm32_status',
            'firmware_timeout':0.35,'require_stm32_connection':False,
            'connection_topic':'/truck/stm32_connected','connection_timeout':0.25,
            'max_measured_speed':0.0,'goal_reached_topic':'/tracking/goal_reached',
        }.items():
            self.declare_parameter(key,default)

        raw_steer_topic = str(self.get_parameter("raw_steering_topic").value)
        raw_speed_topic = str(self.get_parameter("raw_speed_topic").value)
        valid_topic = str(self.get_parameter("controller_valid_topic").value)
        odom_topic = str(self.get_parameter("odom_topic").value)
        emergency_topic = str(
            self.get_parameter("emergency_stop_topic").value
        )
        output_steer_topic = str(
            self.get_parameter("output_steering_topic").value
        )
        output_speed_topic = str(
            self.get_parameter("output_speed_topic").value
        )

        self.enabled = bool(self.get_parameter("start_enabled").value)
        self.require_emergency_topic = bool(
            self.get_parameter("require_emergency_topic").value
        )
        self.require_localization_valid = bool(
            self.get_parameter("require_localization_valid").value)
        self.expected_frame = str(self.get_parameter("expected_frame_id").value)
        self.command_timeout = float(
            self.get_parameter("command_timeout").value
        )
        self.pose_timeout = float(self.get_parameter("pose_timeout").value)
        self.localization_valid_timeout = float(
            self.get_parameter("localization_valid_timeout").value)
        self.max_steer = float(
            self.get_parameter("max_steering_angle").value
        )
        self.max_speed = float(self.get_parameter("max_speed").value)
        self.max_acceleration = float(
            self.get_parameter("max_acceleration").value
        )
        self.max_deceleration = float(
            self.get_parameter("max_deceleration").value
        )
        self.max_steering_rate = float(
            self.get_parameter("max_steering_rate").value
        )
        rate = float(self.get_parameter("publish_rate").value)
        self.period = 1.0 / max(rate, 1.0)
        self.emergency_timeout=float(self.get_parameter('emergency_timeout').value)
        self.require_feedback=bool(self.get_parameter('require_steering_feedback').value)
        self.feedback_timeout=float(self.get_parameter('feedback_timeout').value)
        self.max_feedback_abs=float(self.get_parameter('max_feedback_abs_angle').value)
        self.required_firmware=str(self.get_parameter('required_firmware_id').value)
        self.firmware_timeout=float(self.get_parameter('firmware_timeout').value)
        self.require_connection=bool(self.get_parameter('require_stm32_connection').value)
        self.connection_timeout=float(self.get_parameter('connection_timeout').value)
        self.max_measured_speed=float(self.get_parameter('max_measured_speed').value)
        if not all(math.isfinite(v) and v > 0 for v in (
                self.emergency_timeout,self.feedback_timeout,self.max_feedback_abs,
                self.firmware_timeout,self.connection_timeout,self.command_timeout,self.pose_timeout,
                self.localization_valid_timeout)):
            raise ValueError('safety timeouts and feedback bounds must be positive')
        if not math.isfinite(self.max_measured_speed) or self.max_measured_speed < 0:
            raise ValueError('invalid measured-speed bound')
        self.feedback_angle=None
        self.feedback_valid=False
        self.firmware_ok=False
        self.firmware_id=None
        self.connected=False
        self.measured_speed=0.0
        self.goal_latched=False
        self.last_automatic_stop=None
        self.last_feedback_time=self.last_feedback_valid_time=None
        self.last_firmware_time=self.last_connection_time=None

        self.steering_pub = self.create_publisher(
            Float32, output_steer_topic, 10
        )
        self.speed_pub = self.create_publisher(Float32, output_speed_topic, 10)
        self.state_pub = self.create_publisher(
            Bool, "/tracking/safety_enabled", 10
        )
        self.create_subscription(
            Float32, raw_steer_topic, self.raw_steer_callback, 10
        )
        self.create_subscription(
            Float32, raw_speed_topic, self.raw_speed_callback, 10
        )
        self.create_subscription(Bool, valid_topic, self.valid_callback, 10)
        self.create_subscription(Odometry, odom_topic, self.odom_callback, 10)
        self.create_subscription(
            Bool, str(self.get_parameter("localization_valid_topic").value),
            self.localization_callback, 1)
        self.create_subscription(
            Bool, emergency_topic, self.emergency_callback, 10
        )
        self.software_estop_pub = self.create_publisher(
            Bool, "/tracking/software_emergency_stop",
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_service(
            SetBool, "/trajectory_tracking/emergency_stop",
            self.software_emergency_service)
        self.status_pub=self.create_publisher(String,'/tracking/safety_status',10)
        self.create_subscription(Float32,str(self.get_parameter('steering_feedback_topic').value),self.feedback_callback,10)
        self.create_subscription(Bool,str(self.get_parameter('steering_feedback_valid_topic').value),self.feedback_valid_callback,10)
        self.create_subscription(String,str(self.get_parameter('firmware_status_topic').value),self.firmware_callback,10)
        self.create_subscription(Bool,str(self.get_parameter('connection_topic').value),self.connection_callback,10)
        self.create_subscription(Bool,str(self.get_parameter('goal_reached_topic').value),self.goal_callback,10)
        self.create_service(
            SetBool, "/trajectory_tracking/enable", self.enable_service
        )

        self.desired_steer = 0.0
        self.desired_speed = 0.0
        self.output_steer = 0.0
        self.output_speed = 0.0
        self.controller_valid = False
        self.emergency_stop = False
        # Operator command latch: restart always requires an explicit reset.
        # This is independent of the external emergency-stop input/heartbeat.
        self.software_emergency_stop = True
        self.enabled = False
        self.last_steering_time = None
        self.last_speed_time = None
        self.last_valid_time = None
        self.last_localization_time = None
        self.last_localization_true_time = None
        self.localization_valid = False
        self.last_pose_time = None
        self.last_emergency_time = None
        self.software_estop_pub.publish(Bool(data=True))
        attach_trace(self)
        self.create_timer(self.period, self.timer_callback)
        self.create_timer(0.2,self.publish_status)

        self.get_logger().warn(
            f"Safety output topics: steering={output_steer_topic}, "
            f"speed={output_speed_topic}. Tracking starts DISABLED; software emergency stop is LATCHED."
        )

    def raw_steer_callback(self, message: Float32) -> None:
        self.desired_steer = float(message.data)
        self.last_steering_time = self.get_clock().now()

    def raw_speed_callback(self, message: Float32) -> None:
        self.desired_speed = float(message.data)
        self.last_speed_time = self.get_clock().now()

    def valid_callback(self, message: Bool) -> None:
        self.controller_valid = bool(message.data)
        self.last_valid_time = self.get_clock().now()

    def localization_callback(self, message: Bool) -> None:
        trace_event(self, "localization_callback", valid=bool(message.data))
        now = self.get_clock().now()
        # A late true must not hide an outage when it runs before the timer.
        if (self.require_localization_valid and self.enabled
                and self.last_localization_true_time is not None):
            age = (now - self.last_localization_true_time).nanoseconds * 1.0e-9
            if not 0 <= age <= self.localization_valid_timeout:
                self.trip('localization valid-state timeout')
        self.localization_valid = bool(message.data)
        self.last_localization_time = now
        if self.localization_valid:
            self.last_localization_true_time = now

    def odom_callback(self, message: Odometry) -> None:
        trace_event(self, 'odom_callback',
                    stamp_ns=message.header.stamp.sec*10**9+message.header.stamp.nanosec,
                    frame=message.header.frame_id, child=message.child_frame_id)
        now = self.get_clock().now()
        stamp_ns = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
        age = (now.nanoseconds - stamp_ns) * 1.0e-9
        pose = message.pose.pose
        values = (pose.position.x, pose.position.y, pose.position.z,
                  pose.orientation.x, pose.orientation.y,
                  pose.orientation.z, pose.orientation.w,
                  message.twist.twist.linear.x,message.twist.twist.linear.y,
                  message.twist.twist.angular.z,
                  math.hypot(message.twist.twist.linear.x,message.twist.twist.linear.y))
        norm=math.hypot(pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w)
        if (message.header.frame_id != self.expected_frame
                or message.child_frame_id != 'rear_axle'
                or not -0.05 <= age <= self.pose_timeout
                or not all(math.isfinite(v) for v in values)
                or not math.isfinite(norm) or norm < 1e-6):
            failures = []
            if message.header.frame_id != self.expected_frame:
                failures.append('frame mismatch')
            if message.child_frame_id != 'rear_axle':
                failures.append('child frame mismatch')
            if not -0.05 <= age <= self.pose_timeout:
                failures.append('stale/future timestamp')
            if not all(math.isfinite(v) for v in values):
                failures.append('non-finite values')
            if not math.isfinite(norm) or norm < 1e-6:
                failures.append('invalid quaternion')
            trace_event(self, 'odom_reject', reasons=failures, stamp_ns=stamp_ns)
            self.last_pose_time = None
            self.trip('invalid vehicle odometry frame/timestamp/values')
            return
        self.last_pose_time = now
        trace_event(self, "odom_accept", stamp_ns=stamp_ns, age_s=age)
        self.measured_speed=math.hypot(float(message.twist.twist.linear.x),float(message.twist.twist.linear.y))
        if self.max_measured_speed and self.measured_speed > self.max_measured_speed:
            self.trip('measured vehicle speed exceeds limit')

    def emergency_callback(self, message: Bool) -> None:
        self.emergency_stop = bool(message.data)
        self.last_emergency_time = self.get_clock().now()
        if self.emergency_stop:
            self.trip('external emergency stop asserted')
            self.get_logger().error("Emergency stop asserted")

    def software_emergency_service(self, request, response):
        """Set/reset only the software latch; neither action enables tracking."""
        self.software_emergency_stop = bool(request.data)
        self.enabled = False
        # Stop publication happens in the service callback, bypassing ramp limits.
        self.immediate_stop()
        self.software_estop_pub.publish(Bool(data=self.software_emergency_stop))
        self.publish_status()
        response.success = True
        if self.software_emergency_stop:
            response.message = (
                "Software emergency stop latched; tracking disabled and zero "
                "targets published. Vehicle stop is not acknowledged by this service.")
            self.get_logger().error(response.message)
        else:
            response.message = (
                "Software emergency stop reset; tracking remains disabled. "
                "All safety checks and a separate enable request are still required.")
            self.get_logger().warn(response.message)
        return response

    def trip(self, reason='unspecified safety input fault'):
        # Preserve the first automatic cause while active, before downstream
        # disabled-controller conditions can replace the current status reason.
        if self.enabled:
            trace_event(self, "safety_trip", important=True, reason=reason)
            self.last_automatic_stop = dict(
                reason=reason, ros_time_ns=self.get_clock().now().nanoseconds,
                measured_speed_mps=self.measured_speed,
                localization_valid=self.localization_valid,
                feedback_valid=self.feedback_valid, connected=self.connected,
                controller_valid=self.controller_valid)
            self.get_logger().error('Safety stop: '+reason)
        self.enabled=False
        self.immediate_stop()

    def feedback_callback(self,message):
        angle=float(message.data)
        if not math.isfinite(angle) or abs(angle)>self.max_feedback_abs:
            self.feedback_angle=None
            self.last_feedback_time=None
            if self.require_feedback:self.trip('measured steering feedback out of range or non-finite')
            return
        self.feedback_angle=angle
        self.last_feedback_time=self.get_clock().now()

    def feedback_valid_callback(self,message):
        self.feedback_valid=bool(message.data)
        self.last_feedback_valid_time=self.get_clock().now()
        if self.require_feedback and not self.feedback_valid:self.trip('measured steering feedback invalid')

    def firmware_callback(self,message):
        try:
            payload=json.loads(message.data)
            if not isinstance(payload,dict) or payload.get('type')!='truck':
                raise ValueError('not STM32 truck telemetry')
            self.firmware_id=payload.get('fw')
            if self.firmware_id is not None and not isinstance(self.firmware_id,str):
                raise ValueError('invalid firmware identifier')
            self.firmware_ok=(not self.required_firmware or self.firmware_id==self.required_firmware)
            self.last_firmware_time=self.get_clock().now()
        except (ValueError,TypeError):
            self.firmware_ok=False
            self.firmware_id=None
            self.last_firmware_time=None
        if self.required_firmware and not self.firmware_ok:self.trip('STM32 firmware telemetry invalid or mismatched')

    def connection_callback(self,message):
        self.connected=bool(message.data)
        self.last_connection_time=self.get_clock().now()
        if self.require_connection and not self.connected:self.trip('STM32 disconnected')

    def goal_callback(self,message):
        if message.data:
            self.goal_latched=True
            self.trip('goal reached')
        elif not self.enabled:
            self.goal_latched=False

    def _fresh(self,stamp,timeout):
        return stamp is not None and 0 <= (self.get_clock().now()-stamp).nanoseconds*1e-9 <= timeout

    def publish_status(self):
        ready,reason=self.state_is_fresh()
        self.status_pub.publish(String(data=json.dumps(dict(
            enabled=self.enabled,ready=ready,reason=reason,goal_latched=self.goal_latched,
            software_emergency_stop=self.software_emergency_stop,
            external_emergency_stop=self.emergency_stop,
            external_emergency_heartbeat_fresh=self._fresh(
                self.last_emergency_time,self.emergency_timeout),
            feedback_valid=self.feedback_valid,feedback_angle_rad=self.feedback_angle,
            firmware_id=self.firmware_id,connected=self.connected,
            measured_speed_mps=self.measured_speed,
            localization_valid=self.localization_valid,
            localization_true_age_s=(None if self.last_localization_true_time is None else
                (self.get_clock().now()-self.last_localization_true_time).nanoseconds*1e-9),
            localization_valid_timeout_s=self.localization_valid_timeout,
            last_automatic_stop=self.last_automatic_stop),allow_nan=False)))

    def state_is_fresh(self) -> tuple[bool, str]:
        if self.software_emergency_stop:
            return False, "software emergency stop is latched"
        now = self.get_clock().now()
        for name, stamp in (("steering", self.last_steering_time),
                            ("speed", self.last_speed_time),
                            ("controller validity", self.last_valid_time)):
            if stamp is None:
                return False, f"no {name} received"
            age = (now - stamp).nanoseconds * 1.0e-9
            if not 0 <= age <= self.command_timeout:
                return False, f"{name} timeout ({age:.3f}s)"
        if not all(math.isfinite(v) for v in (
                self.desired_steer, self.desired_speed)):
            return False, "non-finite tracking command"
        if self.require_localization_valid:
            if self.last_localization_true_time is None:
                return False, "no valid localization received"
            true_age = (now - self.last_localization_true_time).nanoseconds * 1.0e-9
            if not 0 <= true_age <= self.localization_valid_timeout:
                return False, "localization valid-state timeout"
            if self.last_localization_time is None:
                return False, "no localization status received"
            age = (now - self.last_localization_time).nanoseconds * 1.0e-9
            if not 0 <= age <= self.pose_timeout:
                return False, "localization validity timeout"
        if self.last_pose_time is None:
            return False, "no vehicle odometry received"
        pose_age = (now - self.last_pose_time).nanoseconds * 1.0e-9
        if pose_age > self.pose_timeout:
            return False, f"vehicle odometry timeout ({pose_age:.3f}s)"
        if self.goal_latched:
            return False, 'goal stop is latched; reload controller while disabled'
        if self.max_measured_speed and self.measured_speed>self.max_measured_speed:
            return False, 'measured vehicle speed exceeds limit'
        if self.require_emergency_topic and not self._fresh(self.last_emergency_time,self.emergency_timeout):
            return False, 'emergency-stop heartbeat missing or stale'
        if self.require_connection and (not self.connected or not self._fresh(self.last_connection_time,self.connection_timeout)):
            return False, 'STM32 connection missing or stale'
        if self.required_firmware and (not self.firmware_ok or not self._fresh(self.last_firmware_time,self.firmware_timeout)):
            return False, 'STM32 firmware telemetry missing, stale or mismatched'
        if self.require_feedback and (not self.feedback_valid or self.feedback_angle is None
                or not self._fresh(self.last_feedback_time,self.feedback_timeout)
                or not self._fresh(self.last_feedback_valid_time,self.feedback_timeout)):
            return False, 'measured steering feedback invalid or stale' 
        if self.emergency_stop:
            return False, "emergency stop is active"
        if not self.controller_valid:
            return False, "controller reports invalid state"
        return True, "ready"

    def enable_service(self, request, response):
        if request.data:
            ready, reason = self.state_is_fresh()
            if not ready:
                response.success = False
                response.message = f"Cannot enable: {reason}"
                self.enabled = False
                self.immediate_stop()
            else:
                self.enabled = True
                response.success = True
                response.message = "Trajectory tracking enabled"
        else:
            self.enabled = False
            self.immediate_stop()
            response.success = True
            response.message = "Trajectory tracking disabled and stopped"
        self.get_logger().info(response.message)
        return response

    def immediate_stop(self) -> None:
        self.output_speed = 0.0
        self.output_steer = 0.0
        if not rclpy.ok():
            return
        self.speed_pub.publish(Float32(data=0.0))
        self.steering_pub.publish(Float32(data=0.0))
        self.state_pub.publish(Bool(data=False))

    @staticmethod
    def rate_limit(
        current: float, desired: float, maximum_step: float
    ) -> float:
        return current + clamp(desired - current, -maximum_step, maximum_step)

    def timer_callback(self) -> None:
        trace_event(self, "safety_timer_callback")
        self.software_estop_pub.publish(Bool(data=self.software_emergency_stop))
        ready, reason = self.state_is_fresh()
        if not self.enabled or not ready:
            if self.enabled and not ready:
                self.trip(reason)
            self.immediate_stop()
            return

        desired_steer = clamp(
            self.desired_steer, -self.max_steer, self.max_steer
        )
        desired_speed = clamp(self.desired_speed, 0.0, self.max_speed)
        steering_step = self.max_steering_rate * self.period
        self.output_steer = self.rate_limit(
            self.output_steer, desired_steer, steering_step
        )
        acceleration_limit = (
            self.max_acceleration
            if desired_speed >= self.output_speed
            else self.max_deceleration
        )
        self.output_speed = self.rate_limit(
            self.output_speed,
            desired_speed,
            acceleration_limit * self.period,
        )
        if not math.isfinite(self.output_steer) or not math.isfinite(
            self.output_speed
        ):
            self.trip('non-finite safety output')
            return
        self.steering_pub.publish(Float32(data=float(self.output_steer)))
        self.speed_pub.publish(Float32(data=float(self.output_speed)))
        self.state_pub.publish(Bool(data=True))


def main(args=None) -> None:
    rclpy.init(args=args)
    node=None
    try:
        node=SafetySupervisor()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except RCLError:
        if rclpy.ok():raise
    finally:
        if node is not None:
            try:
                node.immediate_stop()
            except RCLError:
                if rclpy.ok():raise
            finally:
                close_trace(node)
                node.destroy_node()
        rclpy.try_shutdown()
