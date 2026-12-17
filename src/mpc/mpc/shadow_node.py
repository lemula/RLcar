"""Read-only shadow observer node for LTV-MPC (zero actuator publishers)."""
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

from .controller import LtvMpcController, MpcConfig
from .route import Route

DEFAULT_PATH = '4s.yaml'


def declare_mpc_params(node: Node):
    def p(name, default):
        return node.declare_parameter(name, default).value

    path_file = str(p('path_file', DEFAULT_PATH))
    steering_sign = float(p('steering_sign', -1.0))
    cfg = MpcConfig(
        control_dt=float(p('control_dt', 0.05)),
        horizon=int(p('horizon', 25)),
        wheelbase=float(p('wheelbase', 0.51)),
        min_prediction_speed=float(p('min_prediction_speed', 0.35)),
        nominal_speed_mps=float(p('nominal_speed_mps', 0.47)),
        actuator_tau_s=float(p('actuator_tau_s', 0.20)),
        use_wheel_feedback=bool(p('use_wheel_feedback', True)),
        max_steering_deg=float(p('max_steering_deg', 20.0)),
        max_steering_rate_radps=float(p('max_steering_rate_radps', 0.40)),
        q_ey=float(p('q_ey', 45.0)),
        q_epsi=float(p('q_epsi', 12.0)),
        q_delta_ref=float(p('q_delta_ref', 0.5)),
        r_delta=float(p('r_delta', 0.1)),
        r_ddelta=float(p('r_ddelta', 25.0)),
        terminal_scale=float(p('terminal_scale', 3.0)),
        admm_rho=float(p('admm_rho', 20.0)),
        admm_max_iter=int(p('admm_max_iter', 80)),
        admm_tol=float(p('admm_tol', 1.0e-5)),
    )
    route = Route(path_file)
    controller = LtvMpcController(cfg)
    return route, controller, steering_sign


class MpcShadowNode(Node):
    def __init__(self, node_name: str = 'mpc_shadow'):
        super().__init__(node_name)
        self.route, self.controller, self.steering_sign = declare_mpc_params(self)
        self.origin = None
        self.last_stamp = 0
        self.inputs = {}

        status_topic = '/mpc/shadow_status' if node_name == 'mpc_shadow' else '/mpc/status'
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
        self.create_timer(self.controller.config.control_dt, self.tick)
        cfg = self.controller.config
        self.get_logger().info(
            f'{node_name}: N={cfg.horizon} dt={cfg.control_dt:.3f} L={cfg.wheelbase:.2f} '
            f'tau={cfg.actuator_tau_s:.2f} rate={cfg.max_steering_rate_radps:.2f} path={self.route.file}'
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
            stamp, x, y, yaw, vx, _, _, wheel_rad = self.read_sample()
            station, ey, heading_err, _, _ = self.route.measure(x, y, yaw)
            res = self.controller.solve(
                route=self.route,
                station_m=station,
                ey_m=ey,
                heading_rad=heading_err,
                speed_mps=vx,
                wheel_rad=wheel_rad,
            )
            status = dict(
                valid=True,
                stamp_ns=stamp,
                station_m=station,
                remaining_m=float(self.route.s[-1] - station),
                live_ey_m=float(ey),
                live_heading_rad=float(heading_err),
                live_speed_mps=float(vx),
                physical_target_deg=res.steering_deg,
                requested_delta_deg=res.delta_steering_deg,
                feedforward_deg=res.feedforward_deg,
                raw_steering_rad=float(self.steering_sign * res.steering_rad),
                solve_time_ms=res.solve_time_ms,
                admm_iters=res.admm_iters,
            )
        except (ValueError, ArithmeticError) as exc:
            self.controller.reset()
            status = dict(valid=False, reason=str(exc))
        status.update(shadow_only=True, path_file=self.route.file.name)
        self.output.publish(String(data=json.dumps(status, allow_nan=False)))


def main(args=None):
    rclpy.init(args=args)
    node = MpcShadowNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
