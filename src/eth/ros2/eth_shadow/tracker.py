"""ROS 2 ETH raw controller. Only the existing supervisor may drive truck commands."""
import json
import math
import signal
import time

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
import rclpy
from rclpy._rclpy_pybind11 import RCLError
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, Float32, String

from .adapter import ROUTES, TEST_PATHS
from .control import Loop
from .node import ShadowNode
from .policy import STUDENT_SHA
from .protocol import DT
from .recurrent1214 import (GuidedController, STUDENT_SHA as RECURRENT_SHA,
                            SUPPORTED_ROUTES, load_network)


class Tracker(ShadowNode):
    def load_policy(self):
        self.model_path = self.declare_parameter('model_dir', '').value
        return None if self.model_path else super().load_policy()

    def __init__(self):
        super().__init__('eth_tracking_controller')
        def param(name, value):
            return self.declare_parameter(name, value).value
        self.output_enabled = param('output_enabled', False)
        self.fixed = param('fixed_throttle', 0.)
        self.model_id = 'PP4'
        self.checkpoint_sha = STUDENT_SHA
        nominal_speed = param('model_speed_mps', .6)
        guided = None
        if self.model_path:
            if self.model.path.file.name not in SUPPORTED_ROUTES:
                raise ValueError('eth_1214 supports ' + ', '.join(SUPPORTED_ROUTES))
            guided = GuidedController(load_network(self.model_path), self.model.path, nominal_speed)
            self.model_id, self.checkpoint_sha = 'eth_1214/guided_p3_600', RECURRENT_SHA
        self.loop = Loop(self.model, param('delay_bounds', [0, 0, 0, 0]), guided)
        self.get_logger().info(f'{self.model_id} SHA-256 {self.checkpoint_sha}')
        self.relay = self.loop.bounds[3] > 0
        if self.model.path.file not in [TEST_PATHS / name for name in ROUTES]:
            raise ValueError('unknown ETH experiment route')
        self.fault = None
        self.goal = False
        self.details = {}
        self.actuators = {}
        self.control_odom = self.create_publisher(Odometry, '/eth/control_odometry', 1)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.reference = self.create_publisher(Path, '/tracking/reference_path', latched)
        if self.output_enabled:
            if not param('manual_hardware_estop_ack', False) or not 0 < self.fixed <= .20:
                raise ValueError('hardware acknowledgement and explicit bounded throttle required')
            for key, topic, cls in (
                    ('steer', '/tracking/raw_steering_angle', Float32),
                    ('speed', '/tracking/raw_speed', Float32),
                    ('valid', '/tracking/controller_valid', Bool),
                    ('goal', '/tracking/goal_reached', Bool)):
                self.actuators[key] = self.create_publisher(cls, topic, 1)
            for name, topic, cls in (
                    ('enabled', '/tracking/safety_enabled', Bool),
                    ('sent', '/truck/cmd_steering_angle', Float32),
                    ('software', '/tracking/software_emergency_stop', Bool),
                    ('external', '/truck/emergency_stop', Bool)):
                self.create_subscription(cls, topic, self.callback_for(name), 5)
            if self.relay:
                self.create_subscription(Bool, '/eth/relay_valid', self.callback_for('relay_ok'), 1)

    def on_origin(self, msg):
        previous = self.origin
        super().on_origin(msg)
        if self.origin == previous:
            return
        if previous is not None and self.output_enabled:
            self.stop('local origin changed; restart required', latch=True)
        self.loop.reset()
        if self.origin is None:
            return
        path = Path()
        path.header.frame_id = self.origin.session_frame
        path.header.stamp = self.get_clock().now().to_msg()
        for (x, y), yaw in zip(self.model.path.xy, self.model.path.yaw):
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.orientation.z = math.sin(yaw/2)
            pose.pose.orientation.w = math.cos(yaw/2)
            path.poses.append(pose)
        self.reference.publish(path)

    def callback_for(self, name):
        base = super().callback_for(name)

        def receive(message):
            if self.output_enabled and self.loop.active:
                bad = ((name in ('pose_ok', 'wheel_ok', 'enabled', 'relay_ok') and not message.data)
                       or (name in ('software', 'external') and message.data))
                if bad:
                    self.stop('live gate lost: ' + name, latch=True)
                elif name == 'odom':
                    stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
                    if (stamp <= self.last_stamp or self.origin is None
                            or message.header.frame_id != self.origin.session_frame
                            or message.child_frame_id != 'rear_axle'):
                        self.stop('invalid odometry sequence or frame', latch=True)
            base(message)
        return receive

    def send(self, valid=False, steering=0., speed=0.):
        if not self.actuators or not rclpy.ok():
            return
        self.actuators['goal'].publish(Bool(data=self.goal))
        self.actuators['steer'].publish(Float32(data=float(steering)))
        self.actuators['speed'].publish(Float32(data=float(speed)))
        self.actuators['valid'].publish(Bool(data=bool(valid)))

    def stop(self, reason, latch=False):
        if latch and not self.fault:
            self.fault = reason
        self.loop.reset()
        self.send()
        self.details = dict(reason=self.fault or reason)

    def fresh(self, key):
        if key not in self.inputs or not 0 <= time.monotonic()-self.inputs[key][0] <= .25:
            raise ValueError('missing/stale ' + key)
        return self.inputs[key][1].data

    def cycle(self):
        if self.fault or self.goal:
            self.send()
            return
        start = time.monotonic()
        enabled, sent = False, 0.
        if self.output_enabled:
            enabled = self.fresh('enabled')
            sent = self.fresh('sent')
            if self.fresh('software') or ('external' in self.inputs and self.inputs['external'][1].data):
                raise ValueError('emergency stop latched')
            if self.relay and not self.fresh('relay_ok'):
                raise ValueError('delay bridge not ready')
            if any(self.count_publishers(pub.topic_name) != 1 for pub in self.actuators.values()):
                raise ValueError('non-unique raw control publishers')
            for topic in ('/truck/cmd_steering_angle', '/truck/cmd_speed', '/truck/cmd_throttle',
                          '/tracking/safety_enabled', '/vehicle/local_odometry', '/vehicle/steering_angle'):
                if self.count_publishers(topic) != 1:
                    raise ValueError('missing or duplicate publisher ' + topic)
            if self.relay and self.count_publishers('/delay/actuation/steering_angle') != 1:
                raise ValueError('missing or duplicate delay bridge')
        sample = self.read_sample()
        details, delayed = self.loop.update(sample, sent, enabled, start, self.inputs['odom'][1])
        if time.monotonic()-start > DT:
            raise ValueError('ETH deadline exceeded')
        if delayed is not None:
            self.control_odom.publish(delayed)
        if not self.output_enabled:
            details['reason'] = 'output_disabled'
        self.details = details
        if details['reason'] == 'goal_reached':
            self.goal = True
            self.loop.reset()
            self.send()
        elif details['reason'] == 'tracking' and enabled:
            self.send(True, details['raw_steering_rad'], details['speed_gate_mps'])
        else:
            self.send(valid=details['reason'] == 'ready_to_enable')

    def tick(self):
        try:
            self.cycle()
        except Exception as exc:
            engaged = self.loop.active or ('enabled' in self.inputs and self.inputs['enabled'][1].data)
            self.stop(str(exc), latch=engaged or not isinstance(exc, (ValueError, ArithmeticError)))
        status = dict(self.details, goal_reached=self.goal, output_enabled=self.output_enabled,
                      fault_latched=self.fault is not None,
                      checkpoint_sha256=self.checkpoint_sha, model_id=self.model_id,
                      model_speed_mps=self.loop.guided.v if self.loop.guided else None,
                      path_file=str(self.model.path.file), fixed_throttle=self.fixed,
                      delay_steps=self.loop.bounds, use_local_coordinates=True,
                      local_origin=self.origin.as_dict() if self.origin else None)
        self.output.publish(String(data=json.dumps(status, allow_nan=False)))


def main(args=None):
    rclpy.init(args=args)
    node = Tracker()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        # A terminal interrupt and launch's forwarded interrupt can overlap.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            node.send()
        except RCLError:
            if rclpy.ok():
                raise
        finally:
            if rclpy.ok():
                node.destroy_node()
            rclpy.try_shutdown()
