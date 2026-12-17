"""Read-only shadow observer node for ETH V3 gated controller (no actuator publishers)."""
import json
import math
import time

from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from state_receive.local_frame import LocalOrigin
from std_msgs.msg import Bool, Float32, String
from truck_path_tracking.path_utils import yaw_from_quaternion

from .base_controllers import LIMIT, PidConfig, PurePursuitConfig
from .fusion import DT, GatedController, load_fusion_network
from .route import Route

DEFAULT_PATH = '4s.yaml'


def declare_controller_params(node: Node):
    def p(name, default):
        return node.declare_parameter(name, default).value

    path_file = str(p('path_file', DEFAULT_PATH))
    model_dir = str(p('model_dir', ''))
    model_speed_mps = float(p('model_speed_mps', 0.45))
    base_controller = str(p('base_controller', 'mpc'))
    gate_mode = str(p('gate_mode', 'mix'))
    max_output_steering_deg = float(p('max_output_steering_deg', 20.0))
    steering_sign = float(p('steering_sign', -1.0))

    wheelbase = float(p('wheelbase', 0.51))
    pp_cfg = PurePursuitConfig(
        wheelbase=wheelbase,
        lookahead_base=float(p('pp_lookahead_base', 0.8)),
        lookahead_gain=float(p('pp_lookahead_gain', 1.0)),
        min_lookahead=float(p('pp_min_lookahead', 0.8)),
        max_lookahead=float(p('pp_max_lookahead', 1.6)),
        max_steering_deg=float(p('pp_max_steering_deg', LIMIT)),
        use_guided_path=bool(p('pp_use_guided_path', False)),
    )
    pid_cfg = PidConfig(
        preview_distance=float(p('pid_preview_distance', 0.5)),
        wheelbase=wheelbase,
        kp_preview=float(p('pid_kp_preview', 20.0)),
        ki_preview=float(p('pid_ki_preview', 0.0)),
        kd_preview=float(p('pid_kd_preview', 0.0)),
        kp_yaw=float(p('pid_kp_yaw', 0.5)),
        ki_yaw=float(p('pid_ki_yaw', 0.0)),
        kd_yaw=float(p('pid_kd_yaw', 0.0)),
        kff_curvature=float(p('pid_kff_curvature', 0.0)),
        integral_limit=float(p('pid_integral_limit', 8.0)),
        steer_limit_deg=float(p('pid_steer_limit_deg', 20.0)),
        matching_heading_weight=float(p('pid_matching_heading_weight', 0.5)),
        dt=DT,
    )
    route = Route(path_file)
    network = load_fusion_network(model_dir or None)
    controller = GatedController(
        network,
        route,
        target_speed_mps=model_speed_mps,
        base_controller=base_controller,
        gate_mode=gate_mode,
        max_output_steering_deg=max_output_steering_deg,
        pp_config=pp_cfg,
        pid_config=pid_cfg,
    )
    return route, network, controller, steering_sign


class ShadowNode(Node):
    def __init__(self, node_name: str = 'eth_mpc_gate_shadow'):
        super().__init__(node_name)
        self.route, self.network, self.controller, self.steering_sign = declare_controller_params(self)
        self.origin = None
        self.last_stamp = 0
        self.inputs = {}

        status_topic = '/eth_mpc_gate/shadow_status' if node_name == 'eth_mpc_gate_shadow' else '/eth_mpc_gate/status'
        self.output = self.create_publisher(String, status_topic, 5)

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, '/vehicle/local_origin', self.on_origin, latched)
        for name, topic, typ in (
            ('odom', '/vehicle/local_odometry', Odometry),
            ('pose_ok', '/vehicle/localization_valid_local', Bool),
            ('wheel', '/vehicle/steering_angle', Float32),
            ('wheel_ok', '/vehicle/steering_angle_valid', Bool),
        ):
            self.create_subscription(typ, topic, self.callback_for(name), 1)
        self.create_timer(DT, self.tick)
        self.get_logger().info(
            f'{node_name}: base={self.controller.base.name} mode={self.controller.gate_mode} '
            f'v={self.controller.v:.2f} path={self.route.file} sha256={self.network.weights_sha256[:12]}'
        )

    def on_origin(self, msg: String):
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
            self.route.reset()
            self.controller.reset()

    def callback_for(self, name: str):
        def receive(msg):
            if name in ('pose_ok', 'wheel_ok') and not msg.data:
                self.controller.reset()
                self.inputs.pop('odom' if name == 'pose_ok' else 'wheel', None)
            self.inputs[name] = (time.monotonic(), msg)

        return receive

    def read_sample(self):
        if self.origin is None:
            raise ValueError('waiting for valid local origin')
        now = time.monotonic()
        for key, limit in (('pose_ok', 0.25), ('odom', 0.25), ('wheel_ok', 0.35), ('wheel', 0.35)):
            if key not in self.inputs or not 0.0 <= now - self.inputs[key][0] <= limit:
                raise ValueError('missing/stale ' + key)
            if key.endswith('_ok') and not self.inputs[key][1].data:
                raise ValueError('invalid ' + key)
        odom = self.inputs['odom'][1]
        if odom.header.frame_id != self.origin.session_frame or odom.child_frame_id != 'rear_axle':
            raise ValueError('unexpected session or child frame')
        stamp = odom.header.stamp.sec * 10**9 + odom.header.stamp.nanosec
        age = (self.get_clock().now().nanoseconds - stamp) * 1e-9
        if stamp < self.origin.stamp_ns or not 0.0 <= age <= 0.25:
            raise ValueError('stale or future pose')
        if stamp <= self.last_stamp:
            raise ValueError('non-advancing pose')
        self.last_stamp = stamp

        p, q, v = odom.pose.pose.position, odom.pose.pose.orientation, odom.twist.twist
        if not 0.999 <= math.hypot(q.x, q.y, q.z, q.w) <= 1.001:
            raise ValueError('invalid quaternion')
        yaw = yaw_from_quaternion(q.x, q.y, q.z, q.w)
        return (
            stamp,
            float(p.x),
            float(p.y),
            float(yaw),
            float(v.linear.x),
            float(v.linear.y),
            float(v.angular.z),
            float(self.inputs['wheel'][1].data),
        )

    def tick(self):
        try:
            stamp, x, y, yaw, vx, vy, yaw_rate, wheel_rad = self.read_sample()
            if vx < 0.15:
                raise ValueError('low speed in shadow mode')
            station, ey, heading_err, _, _ = self.route.measure(x, y, yaw)
            _, command_deg, info = self.controller.act(
                station=station,
                x=x,
                y=y,
                yaw=yaw,
                ey=ey,
                heading=heading_err,
                vx=vx,
                vy=vy,
                yaw_rate=yaw_rate,
                wheel_deg=math.degrees(wheel_rad),
            )
            info.pop('features', None)
            status = dict(
                valid=True,
                stamp_ns=stamp,
                station_m=station,
                remaining_m=float(self.route.s[-1] - station),
                live_ey_m=float(ey),
                live_heading_rad=float(heading_err),
                live_speed_mps=float(vx),
                raw_steering_rad=float(self.steering_sign * math.radians(command_deg)),
                **info,
            )
        except (ValueError, ArithmeticError) as exc:
            self.controller.reset()
            status = dict(
                valid=False,
                reason=str(exc),
                base_controller=self.controller.base.name,
                gate_mode=self.controller.gate_mode,
            )
        status.update(
            shadow_only=True,
            weights_sha256=self.network.weights_sha256,
            path_file=self.route.file.name,
        )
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
        if rclpy.ok():
            rclpy.shutdown()
