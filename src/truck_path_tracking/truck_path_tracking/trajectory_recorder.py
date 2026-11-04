"""Record the rear-axle odometry as a cleaned, equally spaced YAML path."""

import json
import math
from pathlib import Path

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from state_receive.local_frame import LocalOrigin
from std_srvs.srv import SetBool, Trigger
import yaml

from .path_utils import (
    Waypoint,
    remove_near_duplicates,
    resample_path,
    yaw_from_quaternion,
)
from .trajectory_recording import RecordingContinuityGuard, RecordingSample


class TrajectoryRecorder(Node):
    def __init__(self) -> None:
        super().__init__("trajectory_recorder")

        self.declare_parameter("odom_topic", "/vehicle/odometry")
        self.declare_parameter("output_file", "/tmp/truck_recorded_path.yaml")
        self.declare_parameter("frame_id", "mocap_world")
        self.declare_parameter("recording_start_enabled", False)
        self.declare_parameter("local_origin_topic", "")
        self.declare_parameter("record_min_distance", 0.08)
        self.declare_parameter("record_min_yaw_change", 0.03)
        self.declare_parameter("duplicate_distance", 0.08)
        self.declare_parameter("resample_spacing", 0.20)
        self.declare_parameter("record_max_interval", 0.30)
        self.declare_parameter("record_max_step", 0.30)
        self.declare_parameter("record_max_implied_speed", 1.0)

        odom_topic = str(self.get_parameter("odom_topic").value)
        self.output_file = str(self.get_parameter("output_file").value)
        self.frame_id = str(self.get_parameter("frame_id").value)
        self.recording = bool(
            self.get_parameter("recording_start_enabled").value
        )
        self.min_distance = float(
            self.get_parameter("record_min_distance").value
        )
        self.min_yaw_change = float(
            self.get_parameter("record_min_yaw_change").value
        )
        self.duplicate_distance = float(
            self.get_parameter("duplicate_distance").value
        )
        self.spacing = float(self.get_parameter("resample_spacing").value)
        self.continuity_guard = RecordingContinuityGuard(
            max_interval=float(
                self.get_parameter("record_max_interval").value
            ),
            max_step=float(self.get_parameter("record_max_step").value),
            max_implied_speed=float(
                self.get_parameter("record_max_implied_speed").value
            ),
        )

        self.origin_topic = str(self.get_parameter("local_origin_topic").value)
        self.origin = self.recording_origin = None
        if self.origin_topic:
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.create_subscription(String, self.origin_topic, self.origin_callback, qos)
        self.points: list[Waypoint] = []
        self.invalid_reason = None
        self.create_subscription(Odometry, odom_topic, self.odom_callback, 20)
        self.create_service(
            SetBool, "/trajectory_recorder/record", self.record_service
        )
        self.create_service(
            Trigger, "/trajectory_recorder/save", self.save_service
        )
        self.get_logger().info(
            "Trajectory recorder ready. Use "
            "`ros2 service call /trajectory_recorder/record "
            "std_srvs/srv/SetBool \"{data: true}\"` to start."
        )

    def origin_callback(self, message):
        try:
            origin = LocalOrigin.from_dict(json.loads(message.data))
            if origin.local_frame != self.frame_id or origin.stamp_ns <= 0:
                raise ValueError('recording/origin frame mismatch')
        except (ValueError, TypeError) as error:
            self.origin = None
            self.recording = False
            self.invalid_reason = str(error)
            return
        self.origin = origin
        if self.recording and self.recording_origin is not None and origin != self.recording_origin:
            self.recording = False
            self.invalid_reason = 'local origin changed during recording'
            return
        if self.recording and self.recording_origin is None:
            self.recording_origin = origin

    def odom_callback(self, message: Odometry) -> None:
        if not self.recording:
            return
        if self.origin_topic and self.recording_origin is None:
            return
        expected_frame = (self.recording_origin.session_frame if self.recording_origin is not None
                          else self.frame_id)
        if message.header.frame_id != expected_frame or message.child_frame_id != 'rear_axle':
            self.recording = False
            self.invalid_reason = 'recording odometry frame mismatch'
            return
        if self.recording_origin is not None:
            stamp_ns = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
            if stamp_ns < self.recording_origin.stamp_ns:
                return
        pose = message.pose.pose
        stamp = (
            float(message.header.stamp.sec)
            + float(message.header.stamp.nanosec) * 1.0e-9
        )
        yaw = yaw_from_quaternion(
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        )
        speed = abs(float(message.twist.twist.linear.x))
        invalid_reason = self.continuity_guard.check(
            RecordingSample(
                stamp=stamp,
                x=float(pose.position.x),
                y=float(pose.position.y),
                yaw=yaw,
                speed=speed,
            )
        )
        if invalid_reason is not None:
            self.recording = False
            self.invalid_reason = invalid_reason
            self.get_logger().error(
                "Trajectory recording invalidated: "
                f"{invalid_reason}. Clear the fault and start a new recording."
            )
            return
        point = Waypoint(
            x=float(pose.position.x),
            y=float(pose.position.y),
            yaw=yaw,
            speed=speed,
        )
        if not self.points:
            self.points.append(point)
            return
        previous = self.points[-1]
        distance = math.hypot(point.x - previous.x, point.y - previous.y)
        yaw_change = abs(math.atan2(
            math.sin(point.yaw - previous.yaw),
            math.cos(point.yaw - previous.yaw),
        ))
        if distance >= self.min_distance or (
            distance >= 0.5 * self.min_distance
            and yaw_change >= self.min_yaw_change
        ):
            self.points.append(point)

    def record_service(self, request, response):
        if request.data:
            if self.origin_topic and self.origin is None:
                response.success = False
                response.message = 'Wait for a valid local origin before recording'
                return response
            self.recording_origin = self.origin
            self.points.clear()
            self.continuity_guard.reset()
            self.invalid_reason = None
            self.recording = True
            response.success = True
            response.message = "Recording started and previous buffer cleared"
        else:
            self.recording = False
            success, message = self.save_path()
            response.success = success
            response.message = message
        self.get_logger().info(response.message)
        return response

    def save_service(self, request, response):
        del request
        success, message = self.save_path()
        response.success = success
        response.message = message
        return response

    def save_path(self) -> tuple[bool, str]:
        if self.invalid_reason is not None:
            return (
                False,
                "Recording is invalid and was not saved: "
                f"{self.invalid_reason}",
            )
        if len(self.points) < 2:
            return False, "Not enough recorded points to save"
        filtered = remove_near_duplicates(self.points, self.duplicate_distance)
        if len(filtered) < 2:
            return (
                False,
                "All recorded points collapsed during duplicate removal",
            )
        sampled = resample_path(filtered, self.spacing)
        output = Path(self.output_file).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "frame_id": self.frame_id,
            "spacing": self.spacing,
            "waypoints": [
                {
                    "x": float(point.x),
                    "y": float(point.y),
                    "yaw": float(point.yaw),
                    "speed": (
                        float(point.speed)
                        if point.speed is not None
                        else 0.0
                    ),
                }
                for point in sampled
            ],
        }
        if self.recording_origin is not None:
            data['frame_id'] = self.recording_origin.session_frame
            data['local_origin'] = self.recording_origin.as_dict()
            data['path_type'] = 'recorded_world_route'
        output.write_text(
            yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return (
            True,
            f"Saved {len(sampled)} resampled waypoints to {output} "
            f"({len(self.points)} raw)",
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TrajectoryRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
