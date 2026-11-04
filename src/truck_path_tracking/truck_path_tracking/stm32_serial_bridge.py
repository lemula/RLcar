"""Send ROS control topics to the truck STM32 over /dev/ttyTHS1."""

from __future__ import annotations

import json
import math
import threading

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, Float32, String

from .stm32_protocol import (
    clamp,
    decode_status_line,
    encode_control_frame,
    extract_steering_feedback_deg,
)

try:
    import serial
except ImportError:
    serial = None


class Stm32SerialBridge(Node):
    def __init__(self) -> None:
        super().__init__("stm32_serial_bridge")

        self.declare_parameter("port", "/dev/ttyTHS1")
        self.declare_parameter("baudrate", 115200)
        self.declare_parameter(
            "steering_topic", "/truck/cmd_steering_angle"
        )
        self.declare_parameter("throttle_topic", "/truck/cmd_throttle")
        self.declare_parameter(
            "steering_feedback_topic",
            "/truck/steering_angle_feedback",
        )
        self.declare_parameter(
            "vehicle_steering_topic", "/vehicle/steering_angle"
        )
        self.declare_parameter(
            "steering_feedback_deg_topic",
            "/truck/steering_angle_feedback_deg",
        )
        self.declare_parameter(
            "vehicle_steering_valid_topic",
            "/vehicle/steering_angle_valid",
        )
        self.declare_parameter("steering_feedback_sign", 1.0)
        self.declare_parameter("steering_feedback_offset_deg", 0.0)
        self.declare_parameter("max_feedback_abs_deg", 35.0)
        self.declare_parameter("steering_feedback_timeout", 0.35)
        self.declare_parameter("max_steering_deg", 30.0)
        self.declare_parameter("command_timeout", 0.25)
        self.declare_parameter("transmit_rate", 50.0)
        self.declare_parameter("reconnect_interval", 1.0)
        self.declare_parameter("dry_run", True)

        self.port = str(self.get_parameter("port").value)
        self.baudrate = int(self.get_parameter("baudrate").value)
        self.max_steering_deg = float(
            self.get_parameter("max_steering_deg").value
        )
        self.command_timeout = float(
            self.get_parameter("command_timeout").value
        )
        self.reconnect_interval = float(
            self.get_parameter("reconnect_interval").value
        )
        self.steering_feedback_sign = float(
            self.get_parameter("steering_feedback_sign").value
        )
        self.steering_feedback_offset_deg = float(
            self.get_parameter("steering_feedback_offset_deg").value
        )
        self.max_feedback_abs_deg = abs(
            float(self.get_parameter("max_feedback_abs_deg").value)
        )
        self.steering_feedback_timeout = float(
            self.get_parameter("steering_feedback_timeout").value
        )
        if self.steering_feedback_sign not in (-1.0, 1.0):
            raise ValueError("steering_feedback_sign must be -1.0 or 1.0")
        if self.steering_feedback_timeout <= 0.0:
            raise ValueError("steering_feedback_timeout must be positive")
        self.dry_run = bool(self.get_parameter("dry_run").value)
        rate = float(self.get_parameter("transmit_rate").value)
        self.period = 1.0 / max(rate, 1.0)

        steering_topic = str(self.get_parameter("steering_topic").value)
        throttle_topic = str(self.get_parameter("throttle_topic").value)
        feedback_topic = str(
            self.get_parameter("steering_feedback_topic").value
        )
        vehicle_steering_topic = str(
            self.get_parameter("vehicle_steering_topic").value
        )
        feedback_deg_topic = str(
            self.get_parameter("steering_feedback_deg_topic").value
        )
        vehicle_valid_topic = str(
            self.get_parameter("vehicle_steering_valid_topic").value
        )

        self.connection_pub = self.create_publisher(
            Bool, "/truck/stm32_connected", 10
        )
        self.feedback_pub = self.create_publisher(
            Float32, feedback_topic, 10
        )
        self.vehicle_steering_pub = self.create_publisher(
            Float32, vehicle_steering_topic, 10
        )
        self.feedback_deg_pub = self.create_publisher(
            Float32, feedback_deg_topic, 10
        )
        validity_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.feedback_valid_pub = self.create_publisher(
            Bool, "/truck/steering_feedback_valid", validity_qos
        )
        self.vehicle_steering_valid_pub = self.create_publisher(
            Bool, vehicle_valid_topic, validity_qos
        )
        self.status_pub = self.create_publisher(
            String, "/truck/stm32_status", 10
        )
        self.create_subscription(
            Float32, steering_topic, self.steering_callback, 10
        )
        self.create_subscription(
            Float32, throttle_topic, self.throttle_callback, 10
        )
        self.steering = 0.0
        self.throttle = 0.0
        self.last_steering_time = None
        self.last_throttle_time = None
        self.last_open_attempt = None
        self.last_steering_feedback_time = None
        self.feedback_is_valid = False
        self.rx_buffer = bytearray()
        self.serial_port = None
        self.serial_lock = threading.Lock()
        self.create_timer(self.period, self.timer_callback)

        mode = "DRY RUN" if self.dry_run else "ACTIVE"
        self.get_logger().warn(
            f"STM32 bridge {mode}: {self.port} at {self.baudrate} baud, "
            "8N1. Steering input is radians; STM32 receives degrees. "
            "Signed throttle [-1, 1]: negative=reverse, zero=neutral, "
            "positive=forward; stale commands use zero."
        )
        self.get_logger().info(
            "Steering feedback: STM32 sensor degrees -> ROS radians on "
            f"{vehicle_steering_topic}"
        )
        self.publish_feedback_valid(False)

    def steering_callback(self, message: Float32) -> None:
        if math.isfinite(message.data):
            self.steering = float(message.data)
            self.last_steering_time = self.get_clock().now()

    def throttle_callback(self, message: Float32) -> None:
        if math.isfinite(message.data):
            self.throttle = clamp(float(message.data), -1.0, 1.0)
            self.last_throttle_time = self.get_clock().now()

    def command_is_fresh(self) -> bool:
        timestamps = (
            self.last_steering_time,
            self.last_throttle_time,
        )
        if any(stamp is None for stamp in timestamps):
            return False
        now = self.get_clock().now()
        return all(
            (now - stamp).nanoseconds * 1.0e-9 <= self.command_timeout
            for stamp in timestamps
        )

    def open_serial(self) -> bool:
        if self.dry_run:
            return True
        if serial is None:
            self.get_logger().error(
                "pyserial is not installed; install package python3-serial",
                throttle_duration_sec=5.0,
            )
            return False
        now = self.get_clock().now()
        if self.last_open_attempt is not None:
            age = (now - self.last_open_attempt).nanoseconds * 1.0e-9
            if age < self.reconnect_interval:
                return False
        self.last_open_attempt = now
        try:
            self.serial_port = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=0.0,
                write_timeout=0.02,
            )
            self.rx_buffer.clear()
            self.get_logger().info(f"Opened STM32 serial port {self.port}")
            self.connection_pub.publish(Bool(data=True))
            return True
        except (OSError, serial.SerialException) as error:
            self.serial_port = None
            self.connection_pub.publish(Bool(data=False))
            self.get_logger().error(
                f"Cannot open {self.port}: {error}",
                throttle_duration_sec=2.0,
            )
            return False

    def close_serial(self) -> None:
        with self.serial_lock:
            if self.serial_port is not None:
                try:
                    self.serial_port.close()
                except (OSError, serial.SerialException):
                    pass
                self.serial_port = None
        if rclpy.ok():
            self.connection_pub.publish(Bool(data=False))
            self.publish_feedback_valid(False)

    def publish_feedback_valid(self, valid: bool) -> None:
        self.feedback_is_valid = valid
        message = Bool(data=valid)
        self.feedback_valid_pub.publish(message)
        self.vehicle_steering_valid_pub.publish(message)

    def handle_status(self, line: bytes) -> None:
        try:
            payload = decode_status_line(line)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
            self.get_logger().warn(
                f"Discarding invalid STM32 status: {error}",
                throttle_duration_sec=1.0,
            )
            return
        if payload is None:
            return

        self.status_pub.publish(
            String(
                data=json.dumps(
                    payload, separators=(",", ":"), allow_nan=False
                )
            )
        )
        sensor_angle_deg = extract_steering_feedback_deg(payload)
        if sensor_angle_deg is None:
            self.publish_feedback_valid(False)
            return
        corrected_angle_deg = (
            self.steering_feedback_sign * sensor_angle_deg
            + self.steering_feedback_offset_deg
        )
        if abs(corrected_angle_deg) > self.max_feedback_abs_deg:
            self.publish_feedback_valid(False)
            self.get_logger().error(
                "Rejected implausible steering feedback "
                f"{corrected_angle_deg:.2f} deg",
                throttle_duration_sec=1.0,
            )
            return

        angle_rad = math.radians(corrected_angle_deg)
        self.feedback_pub.publish(Float32(data=angle_rad))
        self.vehicle_steering_pub.publish(Float32(data=angle_rad))
        self.feedback_deg_pub.publish(Float32(data=corrected_angle_deg))
        self.last_steering_feedback_time = self.get_clock().now()
        self.publish_feedback_valid(True)

    def check_feedback_timeout(self) -> None:
        if self.last_steering_feedback_time is None:
            if self.feedback_is_valid:
                self.publish_feedback_valid(False)
            return
        age = (
            self.get_clock().now() - self.last_steering_feedback_time
        ).nanoseconds * 1.0e-9
        if age > self.steering_feedback_timeout and self.feedback_is_valid:
            self.publish_feedback_valid(False)
            self.get_logger().error(
                f"Steering feedback timeout ({age:.3f}s)",
                throttle_duration_sec=1.0,
            )

    def read_status(self) -> None:
        if self.serial_port is None:
            return
        waiting = self.serial_port.in_waiting
        if waiting <= 0:
            return
        self.rx_buffer.extend(self.serial_port.read(waiting))
        while b"\n" in self.rx_buffer:
            line, _, remainder = self.rx_buffer.partition(b"\n")
            self.rx_buffer = bytearray(remainder)
            if line.strip():
                self.handle_status(line)
        if len(self.rx_buffer) > 4096:
            self.rx_buffer.clear()
            self.get_logger().warn("Cleared oversized STM32 receive buffer")

    def timer_callback(self) -> None:
        self.check_feedback_timeout()
        fresh = self.command_is_fresh()
        steering = self.steering if fresh else 0.0
        throttle = self.throttle if fresh else 0.0
        frame = encode_control_frame(
            steering,
            throttle,
            max_steering_deg=self.max_steering_deg,
        )

        if self.dry_run:
            self.connection_pub.publish(Bool(data=False))
            self.get_logger().info(
                frame.decode("ascii").strip(), throttle_duration_sec=1.0
            )
            return
        if self.serial_port is None and not self.open_serial():
            return

        try:
            with self.serial_lock:
                self.serial_port.write(frame)
                self.read_status()
            self.connection_pub.publish(Bool(data=True))
        except (OSError, serial.SerialException) as error:
            self.get_logger().error(f"STM32 serial error: {error}")
            self.close_serial()

    def stop(self) -> None:
        safe_frame = encode_control_frame(
            0.0, 0.0, max_steering_deg=self.max_steering_deg
        )
        with self.serial_lock:
            if self.serial_port is not None:
                try:
                    self.serial_port.write(safe_frame)
                    self.serial_port.flush()
                except (OSError, serial.SerialException):
                    pass
        self.close_serial()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = Stm32SerialBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
