"""Convert a fresh positive target-speed command into fixed throttle."""

from __future__ import annotations

import math

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float32

from .longitudinal_control import fixed_throttle_for_target


class FixedThrottleController(Node):
    def __init__(self) -> None:
        super().__init__("fixed_throttle_controller")

        self.declare_parameter("target_speed_topic", "/truck/cmd_speed")
        self.declare_parameter("throttle_topic", "/truck/cmd_throttle")
        self.declare_parameter("fixed_throttle", 0.0)
        self.declare_parameter("max_throttle", 0.25)
        self.declare_parameter("stop_target_threshold", 0.02)
        self.declare_parameter("target_timeout", 0.25)
        self.declare_parameter("control_rate", 50.0)

        target_topic = str(self.get_parameter("target_speed_topic").value)
        throttle_topic = str(self.get_parameter("throttle_topic").value)
        self.fixed_throttle = float(
            self.get_parameter("fixed_throttle").value
        )
        self.max_throttle = float(self.get_parameter("max_throttle").value)
        self.stop_target_threshold = float(
            self.get_parameter("stop_target_threshold").value
        )
        self.target_timeout = float(
            self.get_parameter("target_timeout").value
        )
        rate = float(self.get_parameter("control_rate").value)
        self.period = 1.0 / max(rate, 1.0)

        bounded_throttle = fixed_throttle_for_target(
            target_speed=1.0,
            fixed_throttle=self.fixed_throttle,
            stop_target_threshold=self.stop_target_threshold,
            max_throttle=self.max_throttle,
        )
        if bounded_throttle != self.fixed_throttle:
            self.get_logger().warn(
                f"fixed_throttle={self.fixed_throttle:.3f} was limited to "
                f"{bounded_throttle:.3f}."
            )
        self.fixed_throttle = bounded_throttle

        self.throttle_pub = self.create_publisher(
            Float32, throttle_topic, 10
        )
        self.active_pub = self.create_publisher(
            Bool, "/longitudinal/controller_active", 10
        )
        self.create_subscription(
            Float32, target_topic, self.target_callback, 10
        )

        self.target_speed = 0.0
        self.last_target_time = None
        self.create_timer(self.period, self.timer_callback)
        self.get_logger().warn(
            "Fixed-throttle longitudinal mode: "
            f"throttle={self.fixed_throttle:.3f}; fresh positive commands "
            f"on {target_topic} enable output, zero/stale commands stop it."
        )

    def target_callback(self, message: Float32) -> None:
        value = float(message.data)
        if math.isfinite(value):
            self.target_speed = value
            self.last_target_time = self.get_clock().now()

    def target_is_fresh(self) -> bool:
        if self.last_target_time is None:
            return False
        age = (
            self.get_clock().now() - self.last_target_time
        ).nanoseconds * 1.0e-9
        return age <= self.target_timeout

    def publish(self, throttle: float, active: bool) -> None:
        self.throttle_pub.publish(Float32(data=float(throttle)))
        self.active_pub.publish(Bool(data=active))

    def timer_callback(self) -> None:
        if not self.target_is_fresh():
            self.publish(0.0, False)
            self.get_logger().error(
                "Fixed-throttle fail-safe: target speed is missing or stale",
                throttle_duration_sec=1.0,
            )
            return
        throttle = fixed_throttle_for_target(
            target_speed=self.target_speed,
            fixed_throttle=self.fixed_throttle,
            stop_target_threshold=self.stop_target_threshold,
            max_throttle=self.max_throttle,
        )
        self.publish(throttle, True)

    def stop(self) -> None:
        if rclpy.ok():
            self.publish(0.0, False)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FixedThrottleController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
