"""Read-only shadow controller. No actuator publishers, services or serial access."""
import json
import math
import time

from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, Float32, String
from state_receive.local_frame import LocalOrigin
from truck_path_tracking.path_utils import yaw_from_quaternion

from .adapter import Shadow, Template
from .policy import STUDENT_SHA, Student, model_dir
from .protocol import DT

PATH = '4s.yaml'  # Same geometry as the previous default lane_change_local.yaml.


class ShadowNode(Node):
    def __init__(self, node_name='eth_shadow'):
        super().__init__(node_name)
        path = self.declare_parameter('path_file', PATH).value
        self.model = Shadow(Template(path), self.load_policy())
        self.origin = None
        self.last_stamp = 0
        self.inputs = {}
        self.output = self.create_publisher(String, '/eth/shadow/status' if node_name == 'eth_shadow'
                                            else '/eth/tracking/status', 5)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, '/vehicle/local_origin', self.on_origin, latched)
        for name, topic, typ in [
            ('odom', '/vehicle/local_odometry', Odometry),
            ('pose_ok', '/vehicle/localization_valid_local', Bool),
            ('wheel', '/vehicle/steering_angle', Float32),
            ('wheel_ok', '/vehicle/steering_angle_valid', Bool),
        ]:
            self.create_subscription(typ, topic, self.callback_for(name), 1)
        self.create_timer(DT, self.tick)
        self.get_logger().info(f'{node_name}. Path={self.model.path.file}')

    def load_policy(self):
        return Student(model_dir())

    def on_origin(self, msg):
        try:
            origin = LocalOrigin.from_dict(json.loads(msg.data))
            if origin.local_frame != 'tracking_local' or origin.world_frame != 'mocap_world':
                origin = None
        except (ValueError, TypeError, KeyError, AttributeError):
            origin = None
        if origin != self.origin:
            self.origin = origin
            self.last_stamp = 0
            self.inputs.clear()
            self.model.reset()
            self.model.path.station = 0.

    def callback_for(self, name):
        def receive(msg):
            if name in ('pose_ok', 'wheel_ok') and not msg.data:
                self.model.reset()
                self.inputs.pop('odom' if name == 'pose_ok' else 'wheel', None)
            self.inputs[name] = (time.monotonic(), msg)
        return receive

    def read_sample(self):
        if self.origin is None:
            raise ValueError('waiting for valid local origin')
        now = time.monotonic()
        for key, limit in [('pose_ok', .25), ('odom', .25), ('wheel_ok', .35), ('wheel', .35)]:
            if key not in self.inputs or not 0 <= now - self.inputs[key][0] <= limit:
                raise ValueError('missing/stale ' + key)
            if key.endswith('_ok') and not self.inputs[key][1].data:
                raise ValueError('invalid ' + key)
        odom = self.inputs['odom'][1]
        if odom.header.frame_id != self.origin.session_frame or odom.child_frame_id != 'rear_axle':
            raise ValueError('unexpected session or child frame')
        stamp = odom.header.stamp.sec * 10**9 + odom.header.stamp.nanosec
        age = (self.get_clock().now().nanoseconds - stamp) * 1e-9
        if stamp < self.origin.stamp_ns or not 0 <= age <= .25:
            raise ValueError('stale or future pose')
        if stamp <= self.last_stamp:
            raise ValueError('non-advancing pose')
        self.last_stamp = stamp
        p, q, v = odom.pose.pose.position, odom.pose.pose.orientation, odom.twist.twist
        if not .999 <= math.hypot(q.x, q.y, q.z, q.w) <= 1.001:
            raise ValueError('invalid quaternion')
        yaw = yaw_from_quaternion(q.x, q.y, q.z, q.w)
        return (stamp, p.x, p.y, yaw, v.linear.x, v.linear.y,
                v.angular.z, self.inputs['wheel'][1].data)

    def evaluate(self):
        return self.model.step(*self.read_sample())

    def tick(self):
        try:
            status = dict(valid=True, **self.evaluate())
        except (ValueError, ArithmeticError) as exc:
            self.model.reset()
            status = dict(valid=False, reason=str(exc))
        status.update(shadow_only=True, student_sha256=STUDENT_SHA,
                      path_file=self.model.path.file.name)
        self.output.publish(String(data=json.dumps(status, allow_nan=False)))


def main(args=None):
    rclpy.init(args=args)
    node = ShadowNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
