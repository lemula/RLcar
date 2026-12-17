"""ROS 2 ETH V3 gated raw controller node. Only tracking_safety_supervisor drives truck commands."""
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

from .control import ControlLoop
from .fusion import DT
from .shadow_node import ShadowNode


class EthMpcGateTracker(ShadowNode):
    def __init__(self):
        super().__init__('eth_mpc_gate_controller')

        def param(name, default):
            return self.declare_parameter(name, default).value

        self.output_enabled = bool(param('output_enabled', False))
        self.fixed_throttle = float(param('fixed_throttle', 0.0))
        bounds = param('delay_bounds', [0, 0, 0, 0])
        self.loop = ControlLoop(
            self.route,
            self.controller,
            bounds=bounds,
            steering_sign=self.steering_sign,
        )
        self.relay = self.loop.bounds[3] > 0
        self.fault = None
        self.goal = False
        self.details = {}
        self.actuators = {}

        self.control_odom = self.create_publisher(Odometry, '/eth_mpc_gate/control_odometry', 1)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.reference = self.create_publisher(Path, '/tracking/reference_path', latched)

        if self.output_enabled:
            if not bool(param('manual_hardware_estop_ack', False)) or not 0.0 < self.fixed_throttle <= 0.20:
                raise ValueError('hardware acknowledgement and explicit bounded throttle (0, 0.20] required')
            for key, topic, cls in (
                ('steer', '/tracking/raw_steering_angle', Float32),
                ('speed', '/tracking/raw_speed', Float32),
                ('valid', '/tracking/controller_valid', Bool),
                ('goal', '/tracking/goal_reached', Bool),
            ):
                self.actuators[key] = self.create_publisher(cls, topic, 1)
            for name, topic, cls in (
                ('enabled', '/tracking/safety_enabled', Bool),
                ('sent', '/truck/cmd_steering_angle', Float32),
                ('software', '/tracking/software_emergency_stop', Bool),
                ('external', '/truck/emergency_stop', Bool),
            ):
                self.create_subscription(cls, topic, self.callback_for(name), 5)
            if self.relay:
                self.create_subscription(Bool, '/eth_mpc_gate/relay_valid', self.callback_for('relay_ok'), 1)

    def on_origin(self, msg: String):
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
        for (x, y), yaw in zip(self.route.xy, self.route.yaw):
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.orientation.z = math.sin(yaw / 2.0)
            pose.pose.orientation.w = math.cos(yaw / 2.0)
            path.poses.append(pose)
        self.reference.publish(path)

    def callback_for(self, name: str):
        base = super().callback_for(name)

        def receive(message):
            if self.output_enabled and self.loop.active:
                bad = (
                    name in ('pose_ok', 'wheel_ok', 'enabled', 'relay_ok') and not message.data
                ) or (name in ('software', 'external') and message.data)
                if bad:
                    self.stop('live gate lost: ' + name, latch=True)
                elif name == 'odom':
                    stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
                    if (
                        stamp <= self.last_stamp
                        or self.origin is None
                        or message.header.frame_id != self.origin.session_frame
                        or message.child_frame_id != 'rear_axle'
                    ):
                        self.stop('invalid odometry sequence or frame', latch=True)
            base(message)

        return receive

    def send(self, valid: bool = False, steering: float = 0.0, speed: float = 0.0):
        if not self.actuators or not rclpy.ok():
            return
        self.actuators['goal'].publish(Bool(data=self.goal))
        self.actuators['steer'].publish(Float32(data=float(steering)))
        self.actuators['speed'].publish(Float32(data=float(speed)))
        self.actuators['valid'].publish(Bool(data=bool(valid)))

    def stop(self, reason: str, latch: bool = False):
        if latch and not self.fault:
            self.fault = reason
        self.loop.reset()
        self.send()
        self.details = dict(reason=self.fault or reason)

    def fresh(self, key: str):
        if key not in self.inputs or not 0.0 <= time.monotonic() - self.inputs[key][0] <= 0.25:
            raise ValueError('missing/stale ' + key)
        return self.inputs[key][1].data

    def cycle(self):
        if self.fault or self.goal:
            self.send()
            return
        start = time.monotonic()
        enabled, sent = False, 0.0
        if self.output_enabled:
            enabled = self.fresh('enabled')
            sent = self.fresh('sent')
            if self.fresh('software') or ('external' in self.inputs and self.inputs['external'][1].data):
                raise ValueError('emergency stop latched')
            if self.relay and not self.fresh('relay_ok'):
                raise ValueError('delay bridge not ready')
            if any(self.count_publishers(pub.topic_name) != 1 for pub in self.actuators.values()):
                raise ValueError('non-unique raw control publishers')
            for topic in (
                '/truck/cmd_steering_angle',
                '/truck/cmd_speed',
                '/truck/cmd_throttle',
                '/tracking/safety_enabled',
                '/vehicle/local_odometry',
                '/vehicle/steering_angle',
            ):
                if self.count_publishers(topic) != 1:
                    raise ValueError('missing or duplicate publisher ' + topic)
            if self.relay and self.count_publishers('/delay/actuation/steering_angle') != 1:
                raise ValueError('missing or duplicate delay bridge')

        sample = self.read_sample()
        details, delayed = self.loop.update(sample, sent, enabled, start, self.inputs['odom'][1])
        if time.monotonic() - start > DT:
            raise ValueError('eth_mpc_gate control deadline exceeded')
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

        status = dict(
            self.details,
            base_controller=self.controller.base.name,
            gate_mode=self.controller.gate_mode,
            goal_reached=self.goal,
            output_enabled=self.output_enabled,
            fault_latched=self.fault is not None,
            checkpoint_sha256=self.network.weights_sha256,
            model_id=f'eth_mpc_gate_v3/{self.controller.base.name}/{self.controller.gate_mode}',
            model_speed_mps=self.controller.v,
            path_file=str(self.route.file),
            fixed_throttle=self.fixed_throttle,
            delay_steps=list(self.loop.bounds),
            use_local_coordinates=True,
            local_origin=self.origin.as_dict() if self.origin else None,
        )
        self.output.publish(String(data=json.dumps(status, allow_nan=False)))


def main(args=None):
    rclpy.init(args=args)
    node = EthMpcGateTracker()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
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
