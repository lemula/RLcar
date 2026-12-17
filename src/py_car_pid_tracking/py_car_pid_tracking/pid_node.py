"""Publish two-error PID diagnostics and optionally gated steering commands."""

import json
import math
import time

from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped
from state_receive.pipeline_diagnostics import attach_trace, close_trace, trace_event

import rclpy
from rclpy.node import Node
from rclpy._rclpy_pybind11 import RCLError
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, Float32, Float64MultiArray, MultiArrayDimension, String
from std_srvs.srv import Trigger

from truck_path_tracking.path_utils import load_path, resolve_path_file
from state_receive.local_frame import LocalOrigin

from .controller import PidSettings, PreviewPidTracker
from .path_origin import recorded_origin, rebase_points
from .vendor.common import wrap_to_pi


class PidTrackingNode(Node):
    def __init__(self, node_name='pid_tracking_controller'):
        super().__init__(node_name)
        defaults = {
            **vars(PidSettings()), 'path_file': '',
            'odom_topic': '/vehicle/odometry',
            'localization_valid_topic': '/vehicle/localization_valid',
            'raw_steering_topic': '/tracking/raw_steering_angle',
            'raw_speed_topic': '/tracking/raw_speed',
            'controller_valid_topic': '/tracking/controller_valid',
            'safety_enabled_topic': '/tracking/safety_enabled',
            'expected_child_frame': 'rear_axle',
            'control_rate': 20.0, 'pose_timeout': 0.25, 'max_pose_age': 0.0,
            'localization_valid_timeout': 0.25,
            'allow_state_hold': False, 'check_cached_pose_age': True,
            'require_safety_enabled': False,
            'max_start_distance': 0.0, 'max_start_heading_error': math.pi,
            'max_control_interval': 0.25, 'motion_gate_speed_mps': 0.15,
            'steering_sign': -1.0, 'output_enabled': False,
            'use_local_coordinates': False, 'local_frame_id': 'tracking_local',
            'local_origin_topic': '/vehicle/local_origin',
        }
        for key, default in defaults.items():
            self.declare_parameter(key, default)

        def value(key):
            return self.get_parameter(key).value

        settings = PidSettings(**{k: value(k) for k in PidSettings.__dataclass_fields__})
        self.use_local = bool(value('use_local_coordinates'))
        self.local_frame = str(value('local_frame_id'))
        default_path = 'example_path_local.yaml' if self.use_local else 'example_path.yaml'
        self.path_file = resolve_path_file(
            str(value('path_file')) or default_path, 'py_car_pid_tracking')
        self.path_frame, self.points = load_path(
            self.path_file, local_frame=self.local_frame if self.use_local else None)
        if not self.path_frame:
            raise ValueError('path frame must be specified')
        self.source_points = list(self.points)
        self.recorded_origin = recorded_origin(self.path_file, self.path_frame)
        self.path_base_frame = (self.recorded_origin.local_frame if self.recorded_origin is not None
                                else self.path_frame)
        if self.use_local and self.path_base_frame != self.local_frame:
            raise ValueError('local mode requires a path in the configured local frame')
        if self.recorded_origin is not None and not self.use_local:
            raise ValueError('a recorded local path requires local coordinate mode')
        self.origin = self.pending_origin = None
        self.origin_fault = 'waiting for local origin' if self.use_local else None
        self.tracker = PreviewPidTracker(self.points, settings)
        rate = float(value('control_rate'))
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError('control_rate must be finite and positive')
        self.period = 1.0 / rate
        self.pose_timeout = float(value('pose_timeout'))
        self.localization_valid_timeout = float(value('localization_valid_timeout'))
        configured_age = float(value('max_pose_age'))
        self.max_pose_age = configured_age if configured_age > 0 else self.pose_timeout
        if not math.isfinite(configured_age) or configured_age < 0:
            raise ValueError('max_pose_age must be finite and nonnegative')
        self.allow_state_hold = bool(value('allow_state_hold'))
        self.check_cached_pose_age = bool(value('check_cached_pose_age'))
        self.require_safety_enabled = bool(value('require_safety_enabled'))
        self.max_start_distance = float(value('max_start_distance'))
        self.max_start_heading_error = float(value('max_start_heading_error'))
        self.max_interval = float(value('max_control_interval'))
        self.motion_gate = float(value('motion_gate_speed_mps'))
        self.steering_sign = float(value('steering_sign'))
        if not all(math.isfinite(v) and v > 0 for v in (
                self.period, self.pose_timeout, self.max_interval, self.motion_gate,
                self.localization_valid_timeout)):
            raise ValueError('period, timeouts and motion gate must be positive')
        if self.max_interval < self.period:
            raise ValueError('max_control_interval must cover one control period')
        if (not math.isfinite(self.max_start_distance) or self.max_start_distance < 0
                or not 0 < self.max_start_heading_error <= math.pi):
            raise ValueError('invalid start alignment limits')
        if self.steering_sign not in {-1.0, 1.0}:
            raise ValueError('steering_sign must be +1 or -1')
        self.output_enabled = bool(value('output_enabled'))
        self.expected_child = str(value('expected_child_frame'))
        qos = QoSProfile(depth=1)
        self.steering_pub = self.create_publisher(Float32, str(value('raw_steering_topic')), qos)
        self.speed_pub = self.create_publisher(Float32, str(value('raw_speed_topic')), qos)
        self.valid_pub = self.create_publisher(Bool, str(value('controller_valid_topic')), qos)
        self.state_pub = self.create_publisher(Float64MultiArray, '/pid_tracking/state', qos)
        self.preview_pub = self.create_publisher(Float32, '/pid_tracking/preview_error', qos)
        self.heading_pub = self.create_publisher(Float32, '/pid_tracking/heading_error', qos)
        self.physical_pub = self.create_publisher(Float32, '/pid_tracking/steering_physical_rad', qos)
        self.status_pub = self.create_publisher(String, '/pid_tracking/status', qos)
        self.goal_pub = self.create_publisher(Bool, '/tracking/goal_reached', qos)
        path_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.path_pub = self.create_publisher(Path, '/tracking/reference_path', path_qos)
        self.create_subscription(Odometry, str(value('odom_topic')), self.odom_callback, qos)
        self.create_subscription(Bool, str(value('localization_valid_topic')), self.valid_callback, qos)
        self.create_subscription(Bool, str(value('safety_enabled_topic')), self.safety_callback, qos)
        if self.use_local:
            self.create_subscription(String, str(value('local_origin_topic')), self.origin_callback, path_qos)
        self.create_service(Trigger, '/pid_tracking/reload_path', self.reload_path)
        self.current_pose = None
        self.pose_fault = 'no odometry'
        self.last_pose_time = None
        self.last_source_stamp = None
        self.localization_valid = False
        self.last_valid_time = None
        self.last_valid_true_time = None
        self.safety_enabled = False
        self.last_safety_time = None
        self.last_control_time = None
        self.reason = 'waiting for fresh localization'
        self.create_timer(self.period, self.control_loop)
        attach_trace(self)
        self.create_timer(0.5, self.publish_status)
        self.publish_reference()
        self.goal_pub.publish(Bool(data=False))
        self.get_logger().info(
            f'PID states=[preview_error_m, heading_error_rad]; frame={self.path_frame}; '
            f'output_enabled={self.output_enabled}; no longitudinal PID.')

    def odom_callback(self, message):
        trace_event(self, 'odom_callback',
                    stamp_ns=message.header.stamp.sec*10**9+message.header.stamp.nanosec,
                    frame=message.header.frame_id, child=message.child_frame_id)
        pose = message.pose.pose
        q = pose.orientation
        values = (pose.position.x, pose.position.y, q.x, q.y, q.z, q.w)
        stamp_ns = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
        age = (self.get_clock().now().nanoseconds - stamp_ns) * 1e-9
        reason = None
        if self.use_local and self.origin is not None and stamp_ns < self.origin.stamp_ns:
            reason = 'odometry predates current local origin'
        elif message.header.frame_id != self.path_frame:
            reason = 'path/odometry frame mismatch'
        elif message.child_frame_id != self.expected_child:
            reason = 'odometry is not referenced to rear_axle'
        elif not all(math.isfinite(v) for v in values):
            reason = 'non-finite pose'
        elif not -0.05 <= age <= self.max_pose_age:
            reason = 'stale/future odometry timestamp'
        elif self.last_source_stamp is not None and stamp_ns <= self.last_source_stamp:
            reason = 'duplicate/out-of-order odometry timestamp'
        norm = math.sqrt(sum(v * v for v in (q.x, q.y, q.z, q.w)))
        if reason is None and norm < 1e-6:
            reason = 'invalid pose quaternion'
        if reason is not None:
            trace_event(self, "odom_reject", reason=reason, stamp_ns=stamp_ns)
            self.pose_fault = reason
            self.current_pose = None
            return
        qx, qy, qz, qw = (v / norm for v in (q.x, q.y, q.z, q.w))
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        self.current_pose = (float(pose.position.x), float(pose.position.y), yaw)
        self.pose_fault = None
        self.last_source_stamp = stamp_ns
        self.last_pose_time = time.monotonic()
        trace_event(self, "odom_accept", stamp_ns=stamp_ns, age_s=age)

    def origin_callback(self, message):
        try:
            origin = LocalOrigin.from_dict(json.loads(message.data))
            if origin.local_frame != self.local_frame or origin.stamp_ns <= 0:
                raise ValueError('origin metadata does not match configured local frame')
            self.pending_origin = origin
            if self.origin is not None:
                if origin != self.origin:
                    self.origin_fault = 'local origin changed; disable tracking and reload path'
                    self.publish_zero()
                return
            points = (self.source_points if self.recorded_origin is None else
                      rebase_points(self.source_points, self.recorded_origin, origin))
            tracker = PreviewPidTracker(points, self.tracker.settings)
            self.origin = origin
            self.origin_fault = None
            self.path_frame = origin.session_frame
            self.points, self.tracker = points, tracker
            self.publish_reference()
        except (ValueError, TypeError, KeyError) as error:
            self.pending_origin = None
            self.origin_fault = str(error)
            self.publish_zero()

    def valid_callback(self, message):
        trace_event(self, "localization_callback", valid=bool(message.data))
        self.localization_valid = bool(message.data)
        self.last_valid_time = time.monotonic()
        if self.localization_valid:
            self.last_valid_true_time = self.last_valid_time

    def safety_callback(self, message):
        enabled = bool(message.data)
        if self.safety_enabled and not enabled:
            self.tracker.reset_integrators()
        self.safety_enabled = enabled
        self.last_safety_time = time.monotonic()

    def inputs_ready(self, now):
        if self.use_local and self.origin_fault:
            return False, self.origin_fault
        if (self.use_local and self.origin is not None and self.last_source_stamp is not None
                and self.last_source_stamp < self.origin.stamp_ns):
            return False, 'odometry predates current local origin'
        if self.current_pose is None or self.pose_fault:
            return False, self.pose_fault or 'no pose'
        if self.last_pose_time is None or (not self.allow_state_hold
                and now - self.last_pose_time > self.pose_timeout):
            return False, 'odometry receive timeout'
        source_age = (self.get_clock().now().nanoseconds - self.last_source_stamp) * 1e-9
        if source_age < -0.05 or (self.check_cached_pose_age and source_age > self.max_pose_age):
            return False, 'odometry source timestamp timeout'
        if self.last_valid_true_time is None:
            return False, 'no valid localization received'
        if not 0 <= now - self.last_valid_true_time <= self.localization_valid_timeout:
            return False, 'localization valid-state timeout'
        if self.last_valid_time is None or not 0 <= now - self.last_valid_time <= self.pose_timeout:
            return False, 'localization validity timeout'
        if self.require_safety_enabled and (self.last_safety_time is None
                or not 0 <= now - self.last_safety_time <= self.pose_timeout):
            return False, 'safety heartbeat timeout'
        return True, 'ready'

    def publish_zero(self, valid=False):
        trace_event(self, 'control_zero', reason=getattr(self, 'reason', None),
                    pose_fault=getattr(self, 'pose_fault', None))
        if rclpy.ok():
            self.steering_pub.publish(Float32(data=0.0))
            self.speed_pub.publish(Float32(data=0.0))
            self.valid_pub.publish(Bool(data=valid))

    def control_loop(self):
        trace_event(self, "control_callback")
        now = time.monotonic()
        dt = self.period if self.last_control_time is None else now - self.last_control_time
        self.last_control_time = now
        if self.require_safety_enabled and self.tracker.goal_reached:
            self.reason = 'goal_reached'
            self.goal_pub.publish(Bool(data=True))
            self.publish_zero()
            return
        ready, reason = self.inputs_ready(now)
        if not ready or not 0 < dt <= self.max_interval:
            self.reason = reason if not ready else 'control interval timeout'
            self.tracker.reset_integrators()
            self.publish_zero()
            return
        active = (self.output_enabled and self.safety_enabled
                  and self.last_safety_time is not None
                  and now - self.last_safety_time <= self.pose_timeout)
        waiting_to_enable = self.require_safety_enabled and not self.safety_enabled
        if waiting_to_enable:
            x, y, yaw = self.current_pose
            path = self.tracker.path
            distance = math.hypot(x - path['x'][0], y - path['y'][0])
            heading = abs(wrap_to_pi(yaw - path['yaw'][0]))
            if ((self.max_start_distance > 0 and distance > self.max_start_distance)
                    or heading > self.max_start_heading_error):
                self.reason = 'start position/heading is not aligned'
                self.publish_zero()
                return
        try:
            result = self.tracker.update(*self.current_pose, dt, active=active)
            result = self.transform_tracking_result(result, dt, active)
        except ValueError as error:
            self.reason = str(error)
            self.tracker.reset_integrators()
            self.publish_zero()
            return
        state = Float64MultiArray()
        state.layout.dim = [MultiArrayDimension(
            label='preview_error_m,heading_error_rad', size=2, stride=2)]
        state.data = [float(result.error.preview_error), float(result.error.heading_error)]
        self.state_pub.publish(state)
        self.preview_pub.publish(Float32(data=state.data[0]))
        self.heading_pub.publish(Float32(data=state.data[1]))
        self.physical_pub.publish(Float32(data=float(result.steering_rad)))
        self.goal_pub.publish(Bool(data=bool(result.goal_reached)))
        if self.require_safety_enabled and result.goal_reached:
            self.reason = 'goal_reached'
            self.publish_zero()
            return
        if not self.output_enabled:
            self.reason = 'preview_only: motion output disabled'
            self.publish_zero()
            return
        if waiting_to_enable:
            self.reason = 'ready_to_enable'
            self.publish_zero(valid=True)
            return
        self.reason = 'goal_reached' if result.goal_reached else 'tracking'
        self.steering_pub.publish(Float32(data=float(self.steering_sign * result.steering_rad)))
        self.speed_pub.publish(Float32(data=0.0 if result.goal_reached else self.motion_gate))
        self.valid_pub.publish(Bool(data=True))

    def transform_tracking_result(self, result, dt, active):
        """Extension point for bounded steering compensation; PID is unchanged."""
        return result

    def publish_status(self):
        self.status_pub.publish(String(data=json.dumps({
            'reason': self.reason, 'output_enabled': self.output_enabled,
            'state_order': ['preview_error_m', 'heading_error_rad'],
            'goal_reached': bool(self.tracker.goal_reached),
            'path_frame': self.path_frame, 'path_file': self.path_file,
            'preview_distance_m': self.tracker.settings.preview_distance,
            'max_preview_error_m': self.tracker.settings.max_preview_error,
            'pid_gains': self.tracker.settings.gains,
            'longitudinal_mode': 'fixed_throttle_gate',
            'max_pose_age_s': self.max_pose_age,
            'allow_state_hold': self.allow_state_hold,
            'check_cached_pose_age': self.check_cached_pose_age,
            'require_safety_enabled': self.require_safety_enabled,
            'use_local_coordinates': self.use_local, 'origin_fault': self.origin_fault,
            'local_origin': None if self.origin is None else self.origin.as_dict(),
            'receive_timeout_s': self.pose_timeout,
            'localization_valid': self.localization_valid,
            'localization_true_age_s': (None if self.last_valid_true_time is None else
                                      time.monotonic()-self.last_valid_true_time),
            'localization_valid_timeout_s': self.localization_valid_timeout,
        }, allow_nan=False)))

    def publish_reference(self):
        message = Path()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = self.path_frame
        for x, y, yaw in zip(self.tracker.path['x'], self.tracker.path['y'], self.tracker.path['yaw']):
            pose = PoseStamped()
            pose.header = message.header
            pose.pose.position.x, pose.pose.position.y = float(x), float(y)
            pose.pose.orientation.z = math.sin(float(yaw) / 2)
            pose.pose.orientation.w = math.cos(float(yaw) / 2)
            message.poses.append(pose)
        self.path_pub.publish(message)

    def reload_path(self, request, response):
        del request
        if self.safety_enabled:
            response.success = False
            response.message = 'Disable tracking before reloading the path'
            return response
        try:
            frame, points = load_path(
                self.path_file, local_frame=self.local_frame if self.use_local else None)
            source_points = list(points)
            saved_origin = recorded_origin(self.path_file, frame)
            base_frame = saved_origin.local_frame if saved_origin is not None else frame
            if base_frame != self.path_base_frame:
                raise ValueError('reloaded path frame changed')
            if self.use_local:
                if self.pending_origin is None:
                    raise ValueError('no current local origin')
                if saved_origin is not None:
                    points = rebase_points(points, saved_origin, self.pending_origin)
            elif saved_origin is not None:
                raise ValueError('recorded local path requires local mode')
            tracker = PreviewPidTracker(points, self.tracker.settings)
        except (OSError, ValueError, TypeError, KeyError) as error:
            response.success = False
            response.message = str(error)
            return response
        self.tracker = tracker
        self.source_points = source_points
        self.recorded_origin = saved_origin
        self.points = points
        if self.use_local:
            self.origin = self.pending_origin
            self.path_frame = self.origin.session_frame
            self.origin_fault = None
        self.current_pose = None
        self.pose_fault = 'waiting for fresh pose after path reload'
        self.last_pose_time = self.last_source_stamp = self.last_control_time = None
        self.localization_valid = False
        self.last_valid_time = None
        self.last_valid_true_time = None
        self.publish_zero()
        self.goal_pub.publish(Bool(data=False))
        self.publish_reference()
        response.success = True
        response.message = 'Path reloaded; PID state and goal latch reset'
        return response


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = PidTrackingNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except RCLError:
        if rclpy.ok():
            raise
    finally:
        if node is not None:
            try:
                node.publish_zero()
            except RCLError:
                # Only ignore a publish race after ROS has already shut down.
                if rclpy.ok():
                    raise
            finally:
                close_trace(node)
                node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
