"""Convert target and FAST-LIO speeds into forward/neutral throttle."""

from __future__ import annotations

import math

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float32

from .longitudinal_control import LongitudinalCommand, LongitudinalPid, clamp


class LongitudinalController(Node):
    def __init__(self) -> None:
        super().__init__("longitudinal_controller")

        self.declare_parameter("target_speed_topic", "/truck/cmd_speed")
        self.declare_parameter(
            "measured_speed_topic", "/vehicle/estimated_speed"
        )
        self.declare_parameter("throttle_topic", "/truck/cmd_throttle")
        self.declare_parameter("kp", 0.50)
        self.declare_parameter("ki", 0.0)
        self.declare_parameter("kd", 0.0)
        self.declare_parameter("integral_limit", 0.5)
        self.declare_parameter("derivative_alpha", 0.2)
        self.declare_parameter("throttle_feedforward", 0.0)
        self.declare_parameter("max_target_speed", 0.25)
        self.declare_parameter("max_measured_speed", 3.0)
        self.declare_parameter("max_throttle", 0.25)
        self.declare_parameter("stop_target_threshold", 0.02)
        self.declare_parameter("target_timeout", 0.25)
        self.declare_parameter("measured_speed_timeout", 0.25)
        self.declare_parameter("control_rate", 50.0)

        target_topic = str(self.get_parameter("target_speed_topic").value)
        measured_topic = str(
            self.get_parameter("measured_speed_topic").value
        )
        throttle_topic = str(self.get_parameter("throttle_topic").value)

        self.max_target_speed = float(
            self.get_parameter("max_target_speed").value
        )
        self.max_measured_speed = float(
            self.get_parameter("max_measured_speed").value
        )
        self.max_throttle = clamp(
            float(self.get_parameter("max_throttle").value), 0.0, 1.0
        )
        self.stop_target_threshold = float(
            self.get_parameter("stop_target_threshold").value
        )
        self.target_timeout = float(
            self.get_parameter("target_timeout").value
        )
        self.measured_timeout = float(
            self.get_parameter("measured_speed_timeout").value
        )
        self.feedforward = float(
            self.get_parameter("throttle_feedforward").value
        )
        rate = float(self.get_parameter("control_rate").value)
        self.period = 1.0 / max(rate, 1.0)

        self.pid = LongitudinalPid(
            kp=float(self.get_parameter("kp").value),
            ki=float(self.get_parameter("ki").value),
            kd=float(self.get_parameter("kd").value),
            integral_limit=float(
                self.get_parameter("integral_limit").value
            ),
            derivative_alpha=float(
                self.get_parameter("derivative_alpha").value
            ),
        )

        self.throttle_pub = self.create_publisher(
            Float32, throttle_topic, 10
        )
        self.error_pub = self.create_publisher(
            Float32, "/longitudinal/speed_error", 10
        )
        self.effort_pub = self.create_publisher(
            Float32, "/longitudinal/pid_effort", 10
        )
        self.active_pub = self.create_publisher(
            Bool, "/longitudinal/controller_active", 10
        )
        self.create_subscription(
            Float32, target_topic, self.target_callback, 10
        )
        self.create_subscription(
            Float32, measured_topic, self.measured_callback, 10
        )

        self.target_speed = 0.0
        self.measured_speed = 0.0
        self.last_target_time = None
        self.last_measured_time = None
        self.last_control_time = None
        self.create_timer(self.period, self.timer_callback)

        self.get_logger().warn(
            "Forward-only longitudinal output: "
            f"0.0<=throttle<={self.max_throttle:.2f}; "
            "neutral/fail-safe throttle=0.0."
        )

    def target_callback(self, message: Float32) -> None:
        value = float(message.data)
        if math.isfinite(value):
            self.target_speed = clamp(value, 0.0, self.max_target_speed)
            self.last_target_time = self.get_clock().now()

    def measured_callback(self, message: Float32) -> None:
        value = float(message.data)
        if math.isfinite(value) and abs(value) <= self.max_measured_speed:
            self.measured_speed = value
            self.last_measured_time = self.get_clock().now()

    def data_is_fresh(self) -> tuple[bool, str]:
        now = self.get_clock().now()
        if self.last_target_time is None:
            return False, "no target speed"
        if self.last_measured_time is None:
            return False, "no measured speed"
        target_age = (now - self.last_target_time).nanoseconds * 1.0e-9
        measured_age = (now - self.last_measured_time).nanoseconds * 1.0e-9
        if target_age > self.target_timeout:
            return False, f"target speed timeout ({target_age:.3f}s)"
        if measured_age > self.measured_timeout:
            return False, f"measured speed timeout ({measured_age:.3f}s)"
        return True, "ready"

    def publish_command(
        self, command: LongitudinalCommand, active: bool
    ) -> None:
        throttle = clamp(command.throttle, 0.0, self.max_throttle)
        self.throttle_pub.publish(Float32(data=float(throttle)))
        self.error_pub.publish(Float32(data=float(command.error)))
        self.effort_pub.publish(Float32(data=float(command.effort)))
        self.active_pub.publish(Bool(data=active))

    def fail_safe(self, reason: str) -> None:
        self.pid.reset()
        command = LongitudinalCommand(
            throttle=0.0,
            error=0.0,
            effort=0.0,
        )
        self.publish_command(command, False)
        self.get_logger().error(
            f"Longitudinal fail-safe: {reason}", throttle_duration_sec=1.0
        )

    def timer_callback(self) -> None:
        now = self.get_clock().now()
        fresh, reason = self.data_is_fresh()
        if not fresh:
            self.last_control_time = now
            self.fail_safe(reason)
            return

        if self.last_control_time is None:
            dt = self.period
        else:
            dt = (now - self.last_control_time).nanoseconds * 1.0e-9
            dt = clamp(dt, 0.25 * self.period, 4.0 * self.period)
        self.last_control_time = now

        if self.target_speed <= self.stop_target_threshold:
            self.pid.reset()
            command = LongitudinalCommand(
                throttle=0.0,
                error=-self.measured_speed,
                effort=0.0,
            )
        else:
            command = self.pid.update(
                target_speed=self.target_speed,
                measured_speed=self.measured_speed,
                dt=dt,
                max_throttle=self.max_throttle,
                throttle_feedforward=self.feedforward,
            )
        self.publish_command(command, True)

    def stop(self) -> None:
        self.pid.reset()
        if rclpy.ok():
            self.publish_command(
                LongitudinalCommand(
                    throttle=0.0, error=0.0, effort=0.0
                ),
                False,
            )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LongitudinalController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
