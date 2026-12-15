"""Capture calibrated steering feedback and odometry for an optional source sampler."""

import math
import time

from std_msgs.msg import Bool, Float32


class SteeringFeedback:
    def __init__(self, node, topic, valid_topic, timeout, max_angle):
        if not all(math.isfinite(v) and v > 0. for v in (timeout, max_angle)):
            raise ValueError('invalid steering feedback age or angle bound')
        self.timeout, self.max_angle = timeout, max_angle
        self.angle, self.angle_time, self.valid_time = None, None, None
        node.create_subscription(Float32, topic, self.on_angle, 10)
        node.create_subscription(Bool, valid_topic, self.on_valid, 10)

    def on_angle(self, message):
        if math.isfinite(message.data) and abs(message.data) <= self.max_angle:
            self.angle, self.angle_time = float(message.data), time.monotonic()
        else:
            self.angle, self.angle_time = None, None

    def on_valid(self, message):
        self.valid_time = time.monotonic() if message.data else None
        if not message.data:
            self.angle, self.angle_time = None, None

    def snapshot(self, now):
        if (self.angle_time is not None and self.valid_time is not None
                and 0 <= now - self.angle_time <= self.timeout
                and 0 <= now - self.valid_time <= self.timeout):
            return self.angle
        return None


def sensor_sample(message, sequence, wheel_rad):
    pose, twist = message.pose.pose, message.twist.twist
    q = pose.orientation
    return dict(
        stamp_ns=message.header.stamp.sec * 10**9 + message.header.stamp.nanosec,
        frame=message.header.frame_id, child=message.child_frame_id, sequence=sequence,
        xy=[pose.position.x, pose.position.y], quaternion=[q.x, q.y, q.z, q.w],
        velocity=[twist.linear.x, twist.linear.y, twist.angular.z], wheel_rad=wheel_rad,
    )
