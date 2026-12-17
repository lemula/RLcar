"""A guarded Pure Pursuit controller using rear-axle odometry."""

from bisect import bisect_right
import copy
import json
import math

from state_receive.pipeline_diagnostics import attach_trace, close_trace, trace_event

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy._rclpy_pybind11 import RCLError
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, Float32, String
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker

from .tracking_session import TrackingSession
from .tracking_errors import PreviewErrorTracker

from .path_utils import (
    Waypoint,
    clamp,
    cumulative_lengths,
    curvature_at,
    interpolate_at_s,
    load_path,
    normalize_angle,
    quaternion_from_yaw,
    resolve_path_file,
    yaw_from_quaternion,
)


class PurePursuitController(Node):
    def __init__(self, node_name="pure_pursuit_controller") -> None:
        super().__init__(node_name)

        self.declare_parameter("odom_topic", "/vehicle/odometry")
        self.declare_parameter(
            "raw_steering_topic", "/tracking/raw_steering_angle"
        )
        self.declare_parameter("raw_speed_topic", "/tracking/raw_speed")
        self.declare_parameter("path_file", "")
        self.declare_parameter("wheelbase", 2.80)
        self.declare_parameter("steering_sign", 1.0)
        self.declare_parameter("max_steering_angle", 0.45)
        self.declare_parameter("lookahead_base", 2.00)
        self.declare_parameter("lookahead_gain", 1.00)
        self.declare_parameter("min_lookahead", 2.50)
        self.declare_parameter("max_lookahead", 6.00)
        self.declare_parameter("target_speed", 0.15)
        self.declare_parameter("max_speed", 0.25)
        self.declare_parameter("fixed_speed_mode", True)
        self.declare_parameter("max_lateral_acceleration", 0.50)
        self.declare_parameter("minimum_curve_speed", 0.10)
        self.declare_parameter("goal_tolerance", 0.50)
        self.declare_parameter("goal_slowdown_distance", 3.00)
        self.declare_parameter("pose_timeout", 0.30)
        self.declare_parameter("max_pose_age", 0.0)
        self.declare_parameter("check_cached_pose_age", True)
        self.declare_parameter("error_preview_distance", 0.5)
        self.declare_parameter("localization_valid_timeout", 0.25)
        self.declare_parameter("max_cross_track_error", 1.00)
        self.declare_parameter("control_rate", 30.0)
        self.declare_parameter("search_back_segments", 5)
        self.declare_parameter("search_ahead_segments", 120)
        for key, default in {
            "use_local_coordinates": False, "local_frame_id": "tracking_local",
            "local_origin_topic": "/vehicle/local_origin", "expected_child_frame": "rear_axle",
            "require_localization_valid": False, "localization_valid_topic": "/vehicle/localization_valid",
            "require_safety_enabled": False, "safety_enabled_topic": "/tracking/safety_enabled",
            "output_enabled": True, "max_start_distance": 0.0,
            "max_start_heading_error": math.pi, "end_overshoot_tolerance": 0.1,
            "max_tracking_heading_error": math.pi,
        }.items():
            self.declare_parameter(key, default)

        odom_topic = str(self.get_parameter("odom_topic").value)
        steering_topic = str(self.get_parameter("raw_steering_topic").value)
        speed_topic = str(self.get_parameter("raw_speed_topic").value)
        self.path_file = str(self.get_parameter("path_file").value)
        self.wheelbase = float(self.get_parameter("wheelbase").value)
        self.steering_sign = float(self.get_parameter("steering_sign").value)
        self.max_steer = float(
            self.get_parameter("max_steering_angle").value
        )
        self.lookahead_base = float(
            self.get_parameter("lookahead_base").value
        )
        self.lookahead_gain = float(
            self.get_parameter("lookahead_gain").value
        )
        self.min_lookahead = float(
            self.get_parameter("min_lookahead").value
        )
        self.max_lookahead = float(
            self.get_parameter("max_lookahead").value
        )
        self.target_speed = float(self.get_parameter("target_speed").value)
        self.max_speed = float(self.get_parameter("max_speed").value)
        self.fixed_speed_mode = bool(
            self.get_parameter("fixed_speed_mode").value
        )
        self.max_lateral_acceleration = float(
            self.get_parameter("max_lateral_acceleration").value
        )
        self.minimum_curve_speed = float(
            self.get_parameter("minimum_curve_speed").value
        )
        self.goal_tolerance = float(
            self.get_parameter("goal_tolerance").value
        )
        self.goal_slowdown_distance = float(
            self.get_parameter("goal_slowdown_distance").value
        )
        self.pose_timeout = float(self.get_parameter("pose_timeout").value)
        self.max_pose_age = float(self.get_parameter("max_pose_age").value) or self.pose_timeout
        self.check_cached_pose_age = bool(self.get_parameter("check_cached_pose_age").value)
        self.error_preview_distance = float(self.get_parameter("error_preview_distance").value)
        if not all(math.isfinite(v) and v > 0 for v in (self.max_pose_age, self.error_preview_distance)):
            raise ValueError("pose age and error preview distance must be positive")
        self.localization_valid_timeout = float(
            self.get_parameter("localization_valid_timeout").value)
        self.max_cte = float(
            self.get_parameter("max_cross_track_error").value
        )
        self.search_back = int(
            self.get_parameter("search_back_segments").value
        )
        self.search_ahead = int(
            self.get_parameter("search_ahead_segments").value
        )

        if not self.path_file:
            raise RuntimeError("The path_file parameter is required")
        self.use_local = bool(self.get_parameter("use_local_coordinates").value)
        self.local_frame = str(self.get_parameter("local_frame_id").value)
        self.expected_child = str(self.get_parameter("expected_child_frame").value)
        self.require_localization = bool(self.get_parameter("require_localization_valid").value)
        self.require_safety = bool(self.get_parameter("require_safety_enabled").value)
        self.output_enabled = bool(self.get_parameter("output_enabled").value)
        self.max_start_distance = float(self.get_parameter("max_start_distance").value)
        self.max_start_heading = float(self.get_parameter("max_start_heading_error").value)
        self.max_tracking_heading = float(self.get_parameter("max_tracking_heading_error").value)
        self.end_overshoot = float(self.get_parameter("end_overshoot_tolerance").value)
        if not all(math.isfinite(v) and v > 0 for v in (
                self.wheelbase, self.max_steer, self.pose_timeout, self.max_cte,
                self.localization_valid_timeout,
                self.min_lookahead, self.max_lookahead, self.goal_tolerance)):
            raise ValueError('geometry, limits and timeouts must be finite and positive')
        if (not all(math.isfinite(v) and v >= 0 for v in (
                self.target_speed, self.max_speed, self.max_start_distance, self.end_overshoot))
                or not math.isfinite(self.max_start_heading) or not 0 < self.max_start_heading <= math.pi
                or not math.isfinite(self.max_tracking_heading) or not 0 < self.max_tracking_heading <= math.pi
                or self.min_lookahead > self.max_lookahead
                or not all(math.isfinite(v) for v in (self.lookahead_base,self.lookahead_gain))):
            raise ValueError('invalid speed, start alignment or lookahead settings')
        self.path_file = resolve_path_file(self.path_file, "truck_path_tracking")
        self.session = TrackingSession(self.path_file, self.use_local, self.local_frame)
        self.path_frame, self.waypoints = self.session.frame, self.session.points
        self.cumulative = cumulative_lengths(self.waypoints)
        self.last_stamp_ns = None
        self.pose_fault = 'waiting for odometry'
        self.localization_valid = False
        self.last_localization_time = None
        self.last_localization_true_time = None
        self.safety_enabled = False
        self.last_safety_time = None
        self.reason = 'waiting for inputs'
        self.desired_steering = self.desired_run_speed = 0.0
        self.stop_reason = None
        self.error_tracker = None
        self.error_path = None
        self.tracking_errors = None

        self.raw_steering_pub = self.create_publisher(
            Float32, steering_topic, 10
        )
        self.raw_speed_pub = self.create_publisher(Float32, speed_topic, 10)
        self.cte_pub = self.create_publisher(
            Float32, "/tracking/cross_track_error", 10
        )
        self.heading_error_pub = self.create_publisher(Float32, "/tracking/heading_error", 10)
        self.preview_error_pub = self.create_publisher(Float32, "/tracking/preview_error", 10)
        self.remaining_pub = self.create_publisher(
            Float32, "/tracking/remaining_distance", 10
        )
        self.valid_pub = self.create_publisher(
            Bool, "/tracking/controller_valid", 10
        )
        path_qos = QoSProfile(depth=1)
        path_qos.reliability = ReliabilityPolicy.RELIABLE
        path_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.path_pub = self.create_publisher(
            Path, "/tracking/reference_path", path_qos
        )
        self.target_pub = self.create_publisher(
            Marker, "/tracking/lookahead_marker", 10
        )
        self.goal_reached_pub = self.create_publisher(
            Bool, "/tracking/goal_reached", path_qos
        )
        self.status_pub = self.create_publisher(String, "/tracking/controller_status", 10)
        self.create_subscription(Odometry, odom_topic, self.odom_callback, 20)
        self.create_subscription(Bool, str(self.get_parameter("localization_valid_topic").value), self.localization_callback, 10)
        self.create_subscription(Bool, str(self.get_parameter("safety_enabled_topic").value), self.safety_callback, 10)
        if self.use_local:
            self.create_subscription(String, str(self.get_parameter("local_origin_topic").value),
                                     self.origin_callback, path_qos)
        self.create_service(
            Trigger,
            "/trajectory_tracking/reload_path",
            self.reload_path_callback,
        )

        self.current_odom = None
        self.last_pose_receive_time = None
        self.current_segment = 0
        self.have_projection = False
        self.goal_reached = False
        self.goal_reached_pub.publish(Bool(data=False))

        rate = float(self.get_parameter("control_rate").value)
        self.create_timer(1.0 / max(rate, 1.0), self.control_loop)
        self.create_timer(1.0, self.publish_reference_path)
        attach_trace(self)
        self.create_timer(0.2, self.publish_status)
        self.publish_reference_path()
        self.get_logger().info(
            f"Loaded {len(self.waypoints)} waypoints, "
            f"length={self.cumulative[-1]:.2f} m, frame={self.path_frame}"
        )

    @staticmethod
    def load_path_data(path_file: str):
        path_frame, waypoints = load_path(path_file)
        cumulative = cumulative_lengths(waypoints)
        if cumulative[-1] < 1.0e-6:
            raise RuntimeError("Path length is zero")
        return path_frame, waypoints, cumulative

    def reload_path_callback(self, request, response):
        del request
        if self.safety_enabled or (self.require_safety and not self._fresh(self.last_safety_time)):
            response.success = False
            response.message = 'Wait for fresh disabled safety before reloading the path'
            return response
        self.publish_zero(False)
        try:
            path_file = resolve_path_file(
                str(self.get_parameter("path_file").value), "truck_path_tracking"
            )
            candidate = TrackingSession(path_file, self.use_local, self.local_frame)
            if candidate.base_frame != self.session.base_frame:
                raise ValueError('path base frame cannot change during reload')
            if self.use_local:
                if self.session.pending_origin is None:
                    raise ValueError('no valid current local origin')
                candidate.bind(self.session.pending_origin)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
            response.success, response.message = False, f'Path reload rejected: {error}'
            return response
        self.session = candidate
        self.path_file = path_file
        self.path_frame, self.waypoints = candidate.frame, candidate.points
        self.cumulative = cumulative_lengths(self.waypoints)
        self.current_segment, self.have_projection = 0, False
        self.goal_reached, self.stop_reason = False, None
        self.current_odom = self.last_pose_receive_time = self.last_stamp_ns = None
        self.localization_valid, self.last_localization_time = False, None
        self.last_localization_true_time = None
        self.pose_fault = 'waiting for fresh state after reload'
        self.goal_reached_pub.publish(Bool(data=False))
        self.publish_reference_path()
        response.success, response.message = True, 'Path reloaded; stopped until fresh inputs'
        return response

    def odom_callback(self, message: Odometry) -> None:
        trace_event(self, 'odom_callback',
                    stamp_ns=message.header.stamp.sec*10**9+message.header.stamp.nanosec,
                    frame=message.header.frame_id, child=message.child_frame_id)
        pose = message.pose.pose
        q = pose.orientation
        values = (pose.position.x, pose.position.y, pose.position.z, q.x, q.y, q.z, q.w,
                  message.twist.twist.linear.x, message.twist.twist.linear.y,
                  message.twist.twist.angular.z)
        stamp_ns = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
        age = (self.get_clock().now().nanoseconds - stamp_ns) * 1e-9
        reason = None
        if message.header.frame_id != self.path_frame or message.child_frame_id != self.expected_child:
            reason = 'path/odometry frame or vehicle reference mismatch'
        elif not all(math.isfinite(v) for v in values):
            reason = 'non-finite odometry'
        elif not -0.05 <= age <= self.max_pose_age:
            reason = 'stale/future odometry timestamp'
        elif self.last_stamp_ns is not None and stamp_ns <= self.last_stamp_ns:
            reason = 'duplicate/out-of-order odometry'
        elif self.session.origin is not None and stamp_ns < self.session.origin.stamp_ns:
            reason = 'odometry predates current origin'
        norm = math.hypot(q.x,q.y,q.z,q.w)
        if reason is None and (not math.isfinite(norm) or norm < 1e-6):
            reason = 'invalid odometry quaternion'
        if reason:
            trace_event(self, "odom_reject", reason=reason, stamp_ns=stamp_ns)
            self.current_odom = self.last_pose_receive_time = None
            self.pose_fault = reason
            self.publish_zero(False)
            return
        self.current_odom = copy.deepcopy(message)
        orientation = self.current_odom.pose.pose.orientation
        orientation.x,orientation.y,orientation.z,orientation.w = (v/norm for v in (q.x,q.y,q.z,q.w))
        self.last_stamp_ns = stamp_ns
        self.last_pose_receive_time = self.get_clock().now()
        self.pose_fault = None
        trace_event(self, "odom_accept", stamp_ns=stamp_ns, age_s=age)

    def _fresh(self, stamp):
        return stamp is not None and 0 <= (self.get_clock().now()-stamp).nanoseconds*1e-9 <= self.pose_timeout

    def origin_callback(self, message):
        try:
            changed = self.session.accept_origin(json.loads(message.data))
            if changed:
                self.path_frame, self.waypoints = self.session.frame,self.session.points
                self.cumulative = cumulative_lengths(self.waypoints)
                self.current_segment,self.have_projection = 0,False
                self.publish_reference_path()
            if changed or self.session.fault:
                self.current_odom = self.last_pose_receive_time = None
                self.pose_fault = 'waiting for state in current origin'
                self.publish_zero(False)
        except (ValueError,TypeError,KeyError) as error:
            self.session.pending_origin = None
            self.session.fault = str(error)
            self.current_odom = self.last_pose_receive_time = None
            self.publish_zero(False)

    def localization_callback(self, message):
        trace_event(self, "localization_callback", valid=bool(message.data))
        self.localization_valid = bool(message.data)
        self.last_localization_time = self.get_clock().now()
        if self.localization_valid:
            self.last_localization_true_time = self.last_localization_time

    def safety_callback(self, message):
        enabled = bool(message.data)
        if self.safety_enabled and not enabled:
            self.current_segment,self.have_projection = 0,False
        self.safety_enabled = enabled
        self.last_safety_time = self.get_clock().now()

    def publish_status(self):
        self.status_pub.publish(String(data=json.dumps(dict(
            reason=self.reason,output_enabled=self.output_enabled,
            path_file=self.path_file,path_frame=self.path_frame,
            goal_latched=self.goal_reached,stop_reason=self.stop_reason,
            origin_fault=self.session.fault,
            local_origin=None if self.session.origin is None else self.session.origin.as_dict(),
            desired_steering_rad=self.desired_steering,desired_run_speed=self.desired_run_speed,
            tracking_errors=self.tracking_errors,
            localization_valid=self.localization_valid,
            localization_true_age_s=(None if self.last_localization_true_time is None else
                (self.get_clock().now()-self.last_localization_true_time).nanoseconds*1e-9),
            localization_valid_timeout_s=self.localization_valid_timeout,
        ),allow_nan=False)))

    def closest_projection(self, x: float, y: float):
        segment_count = len(self.waypoints) - 1
        if not self.have_projection:
            start = 0
            # A closed route overlaps its start. Acquire the outgoing branch first.
            end = min(segment_count, self.search_ahead) if self.session.closed else segment_count
        else:
            start = max(0, self.current_segment - self.search_back)
            end = min(segment_count, self.current_segment + self.search_ahead)

        best = None
        for index in range(start, end):
            first = self.waypoints[index]
            second = self.waypoints[index + 1]
            dx = second.x - first.x
            dy = second.y - first.y
            length_squared = dx * dx + dy * dy
            if length_squared < 1.0e-12:
                continue
            ratio = clamp(
                ((x - first.x) * dx + (y - first.y) * dy) / length_squared,
                0.0,
                1.0,
            )
            projection_x = first.x + ratio * dx
            projection_y = first.y + ratio * dy
            error_x = x - projection_x
            error_y = y - projection_y
            distance_squared = error_x * error_x + error_y * error_y
            segment_length = math.sqrt(length_squared)
            path_s = self.cumulative[index] + ratio * segment_length
            signed_cte = (
                dx * error_y - dy * error_x
            ) / segment_length
            candidate = (
                distance_squared,
                index,
                path_s,
                signed_cte,
                projection_x,
                projection_y,
            )
            if best is None or candidate[0] < best[0]:
                best = candidate
        if best is None:
            raise RuntimeError("No valid path segment found")
        self.current_segment = max(self.current_segment, best[1])
        self.have_projection = True
        return best

    def desired_speed(self, target_s: float, remaining: float) -> float:
        if self.fixed_speed_mode:
            return clamp(self.target_speed, 0.0, self.max_speed)
        target_index = max(
            1,
            min(
                len(self.waypoints) - 2,
                bisect_right(self.cumulative, target_s) - 1,
            ),
        )
        curvature = abs(curvature_at(self.waypoints, target_index))
        if curvature > 1.0e-6:
            curve_speed = math.sqrt(
                max(0.0, self.max_lateral_acceleration) / curvature
            )
        else:
            curve_speed = self.max_speed
        speed = min(self.target_speed, self.max_speed, curve_speed)
        waypoint_speed = self.waypoints[target_index].speed
        if waypoint_speed is not None and waypoint_speed > 0.0:
            speed = min(speed, waypoint_speed)
        if self.goal_slowdown_distance > 1.0e-6:
            speed *= clamp(
                remaining / self.goal_slowdown_distance,
                0.0,
                1.0,
            )
        if remaining > self.goal_tolerance:
            speed = max(min(speed, self.max_speed), self.minimum_curve_speed)
        return speed

    def publish_zero(self, valid: bool = False) -> None:
        trace_event(self, 'control_zero', reason=getattr(self, 'reason', None),
                    pose_fault=getattr(self, 'pose_fault', None))
        if not rclpy.ok():
            return
        self.raw_steering_pub.publish(Float32(data=0.0))
        self.raw_speed_pub.publish(Float32(data=0.0))
        self.valid_pub.publish(Bool(data=valid))

    def control_loop(self) -> None:
        trace_event(self, "control_callback")
        if self.goal_reached:
            self.reason = self.stop_reason or 'goal_reached'
            self.publish_zero(False)
            return
        reason = self.session.fault or self.pose_fault
        if reason is None and (self.current_odom is None or not self._fresh(self.last_pose_receive_time)):
            reason = 'odometry receive timeout'
        if reason is None:
            age = (self.get_clock().now().nanoseconds-self.last_stamp_ns)*1e-9
            if age < -0.05 or (self.check_cached_pose_age and age > self.max_pose_age):
                reason = 'odometry source timestamp timeout'
        if reason is None and self.require_localization:
            if self.last_localization_true_time is None:
                reason = 'no valid localization received'
            else:
                true_age = (self.get_clock().now()-self.last_localization_true_time).nanoseconds*1e-9
                if not 0 <= true_age <= self.localization_valid_timeout:
                    reason = 'localization valid-state timeout'
            if reason is None and not self._fresh(self.last_localization_time):
                reason = 'localization status timeout'
        if reason is None and self.require_safety and not self._fresh(self.last_safety_time):
            reason = 'safety heartbeat timeout'
        if reason:
            self.reason = reason
            self.publish_zero(False)
            return
        pose = self.current_odom.pose.pose
        x = float(pose.position.x)
        y = float(pose.position.y)
        yaw = yaw_from_quaternion(
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        )
        speed = abs(float(self.current_odom.twist.twist.linear.x))
        if not self.safety_enabled:
            first = self.waypoints[0]
            distance = math.hypot(x-first.x,y-first.y)
            heading = abs(normalize_angle(yaw-first.yaw))
            if ((self.max_start_distance > 0 and distance > self.max_start_distance)
                    or heading > self.max_start_heading):
                self.reason = 'start position/heading is not aligned'
                self.publish_zero(False)
                return
        projection = self.closest_projection(x, y)
        path_s = projection[2]
        cte = projection[3]
        remaining = max(0.0, self.cumulative[-1] - path_s)
        reference=interpolate_at_s(self.waypoints,self.cumulative,path_s)
        if abs(normalize_angle(yaw-reference.yaw))>self.max_tracking_heading:
            self.reason='tracking heading error exceeds limit'
            self.publish_zero(False)
            return
        final = self.waypoints[-1]
        goal_distance = math.hypot(final.x - x, final.y - y)
        self.cte_pub.publish(Float32(data=float(cte)))
        self.remaining_pub.publish(Float32(data=float(remaining)))

        if abs(cte) > self.max_cte:
            self.reason = 'cross-track error exceeds limit'
            self.get_logger().error(
                f"Cross-track error {cte:.2f} m exceeds {self.max_cte:.2f} m",
                throttle_duration_sec=1.0,
            )
            self.publish_zero(False)
            return
        for previous in reversed(self.waypoints[:-1]):
            final_dx,final_dy = final.x-previous.x,final.y-previous.y
            final_length = math.hypot(final_dx,final_dy)
            if final_length > 1e-6:
                break
        passed = ((x-final.x)*final_dx+(y-final.y)*final_dy)/max(final_length,1e-9)
        if remaining <= self.goal_tolerance and (goal_distance <= self.goal_tolerance or passed > self.end_overshoot):
            self.goal_reached = True
            self.stop_reason = 'path_end_passed' if passed > self.end_overshoot else 'goal_reached'
            self.reason = self.stop_reason
            self.goal_reached_pub.publish(Bool(data=True))
            self.publish_zero(False)
            return

        lookahead = clamp(
            self.lookahead_base + self.lookahead_gain * speed,
            self.min_lookahead,
            self.max_lookahead,
        )
        target_s = min(self.cumulative[-1], path_s + lookahead)
        target = interpolate_at_s(self.waypoints, self.cumulative, target_s)
        dx = target.x - x
        dy = target.y - y
        actual_lookahead = max(0.05, math.hypot(dx, dy))
        alpha = normalize_angle(math.atan2(dy, dx) - yaw)
        steering = math.atan2(
            2.0 * self.wheelbase * math.sin(alpha),
            actual_lookahead,
        )
        steering = self.steering_sign * clamp(
            steering, -self.max_steer, self.max_steer
        )
        try:
            if self.error_path is not self.waypoints:
                self.error_tracker = PreviewErrorTracker(self.waypoints)
                self.error_path = self.waypoints
            self.tracking_errors = self.error_tracker.update(
                x, y, yaw, self.error_preview_distance,
                self.search_ahead, self.search_back)
            self.tracking_errors['rear_cross_track_error_m'] = cte
            self.heading_error_pub.publish(Float32(data=self.tracking_errors['heading_error_rad']))
            self.preview_error_pub.publish(Float32(data=self.tracking_errors['preview_error_m']))
            steering = self.transform_steering(steering, self.tracking_errors)
            if not math.isfinite(steering) or abs(steering) > self.max_steer + 1e-6:
                raise ValueError('invalid fused steering')
        except (ValueError, RuntimeError) as error:
            self.reason = 'tracking observation/policy fault: ' + str(error)
            self.publish_zero(False)
            return
        command_speed = self.desired_speed(target_s, remaining)

        self.desired_steering,self.desired_run_speed = float(steering),float(command_speed)
        if not self.output_enabled:
            self.reason = 'preview_only: motion output disabled'
            self.publish_zero(False)
        elif self.require_safety and not self.safety_enabled:
            self.reason = 'ready_to_enable'
            self.publish_zero(True)
        else:
            self.reason = 'tracking'
            self.raw_steering_pub.publish(Float32(data=float(steering)))
            self.raw_speed_pub.publish(Float32(data=float(command_speed)))
            self.valid_pub.publish(Bool(data=True))
        self.publish_target(target)

    def transform_steering(self, steering, errors):
        """Identity hook; residual policies execute before final safety gating."""
        return steering

    def publish_reference_path(self) -> None:
        message = Path()
        message.header.frame_id = self.path_frame
        message.header.stamp = self.get_clock().now().to_msg()
        for waypoint in self.waypoints:
            pose = PoseStamped()
            pose.header = message.header
            pose.pose.position.x = waypoint.x
            pose.pose.position.y = waypoint.y
            qx, qy, qz, qw = quaternion_from_yaw(waypoint.yaw)
            pose.pose.orientation.x = qx
            pose.pose.orientation.y = qy
            pose.pose.orientation.z = qz
            pose.pose.orientation.w = qw
            message.poses.append(pose)
        self.path_pub.publish(message)

    def publish_target(self, waypoint: Waypoint) -> None:
        marker = Marker()
        marker.header.frame_id = self.path_frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "pure_pursuit_target"
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = waypoint.x
        marker.pose.position.y = waypoint.y
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.5
        marker.scale.y = 0.5
        marker.scale.z = 0.5
        marker.color.r = 1.0
        marker.color.g = 0.2
        marker.color.a = 1.0
        self.target_pub.publish(marker)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = PurePursuitController()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except RCLError:
        if rclpy.ok():
            raise
    finally:
        if node is not None:
            try:
                node.publish_zero(False)
            except RCLError:
                if rclpy.ok():
                    raise
            finally:
                close_trace(node)
                node.destroy_node()
        rclpy.try_shutdown()
