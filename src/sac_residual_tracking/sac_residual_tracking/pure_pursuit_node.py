"""Pure Pursuit + history-target SAC, before the existing safety supervisor."""

import json
import math
from pathlib import Path
import time

from ament_index_python.packages import get_package_share_directory
import rclpy
from std_msgs.msg import Float32, Float64MultiArray, String
from truck_path_tracking.pure_pursuit_controller import PurePursuitController

from .core import ResidualState
from .history_target.observations import (
    FEATURE_NAMES, PATH_TARGET_PROTOCOL, ObservationHistory, path_observation_features,
)


class PurePursuitSacNode(PurePursuitController):
    def __init__(self):
        super().__init__('pure_pursuit_controller')
        for name, value in dict(
                compensation_enabled=False, model_dir='', model_backend='tensorrt',
                residual_limit_deg=2.0, residual_step_limit_deg=0.1,
                applied_command_topic='/truck/cmd_steering_angle',
                command_feedback_timeout=0.25, inference_timeout_s=0.05).items():
            self.declare_parameter(name, value)
        value = lambda key: self.get_parameter(key).value
        self.compensation_enabled = bool(value('compensation_enabled'))
        self.model_backend = str(value('model_backend'))
        self.residual = ResidualState(float(value('residual_limit_deg')),
                                     float(value('residual_step_limit_deg')))
        self.command_timeout = float(value('command_feedback_timeout'))
        self.inference_timeout = float(value('inference_timeout_s'))
        self.period = 1 / float(value('control_rate'))
        if (self.steering_sign not in (-1., 1.) or not all(math.isfinite(v) and v > 0
                for v in (self.period, self.command_timeout, self.inference_timeout))):
            raise ValueError('invalid SAC sign or timing budget')
        self.policy = None
        self.model_error = None
        self.history = ObservationHistory(24)
        self.model_protocol = 'history_target'
        self.feature_names = FEATURE_NAMES
        self.command_rad = self.command_time = self.last_step = None
        self.last_session = self.session
        self.last_inference_s = 0.
        self.base_deg = self.fused_deg = 0.
        if self.compensation_enabled:
            try:
                from .history_adapter import HistoryTargetPolicy
                directory = str(value('model_dir')) or str(Path(
                    get_package_share_directory('sac_residual_tracking')) /
                    'models/history11_anchor_30k_r4')
                self.policy = HistoryTargetPolicy(
                    directory, self.period, self.error_preview_distance,
                    math.degrees(self.max_steer), self.residual.limit,
                    self.residual.step, self.model_backend, allow_path_history=True)
                self.history = self.policy.history
                self.model_protocol = self.policy.protocol
                self.feature_names = self.policy.feature_names
            except Exception as error:
                self.model_error = f'{type(error).__name__}: {error}'
                self.get_logger().error('SAC unavailable; motion inhibited: '+self.model_error)
        self.observation_pub = self.create_publisher(Float64MultiArray, '/sac_tracking/observation', 10)
        self.residual_pub = self.create_publisher(Float32, '/sac_tracking/residual_deg', 10)
        self.rl_status_pub = self.create_publisher(String, '/sac_tracking/status', 10)
        self.create_subscription(Float32, str(value('applied_command_topic')), self.command_callback, 1)

    def command_callback(self, message):
        command = float(message.data) / self.steering_sign
        if not math.isfinite(command) or abs(command) > self.max_steer+1e-4:
            self.command_rad = self.command_time = None
            return
        self.command_rad, self.command_time = command, time.monotonic()

    def reset_history(self):
        self.history.reset()
        self.residual.reset()
        self.last_step = None
        self.error_tracker = self.error_path = None
        self.tracking_errors = None
        self.base_deg = self.fused_deg = self.last_inference_s = 0.
        self.residual_pub.publish(Float32(data=0.))

    def safety_callback(self, message):
        if self.safety_enabled != bool(message.data):
            self.reset_history()
        super().safety_callback(message)

    def control_loop(self):
        if (self.session is not self.last_session
                or (self.error_path is not None and self.error_path is not self.waypoints)):
            self.reset_history()
            self.last_session = self.session
        super().control_loop()
        if self.reason not in {'tracking', 'ready_to_enable', 'preview_only: motion output disabled'}:
            self.reset_history()

    def transform_steering(self, steering, errors):
        now = time.monotonic()
        dt = self.period if self.last_step is None else now-self.last_step
        self.last_step = now
        if not 0 < dt <= 1.5*self.period:
            raise ValueError('SAC sample interval exceeds training budget')
        if self.command_time is None or not 0 <= now-self.command_time <= self.command_timeout:
            raise ValueError('post-safety command missing or stale')
        if self.compensation_enabled and self.policy is None:
            raise ValueError('SAC model unavailable: '+str(self.model_error))
        path_features = ()
        if self.model_protocol == PATH_TARGET_PROTOCOL:
            if self.last_stamp_ns is None:
                raise ValueError('measurement source timestamp is unavailable')
            age_s = max(0., (self.get_clock().now().nanoseconds - self.last_stamp_ns) * 1e-9)
            # Use the delayed preview projection, as in the PID observation.
            preview = self.error_tracker
            path_features = path_observation_features(
                {'s': preview.s, 'curvature': preview.curvature}, preview.index, age_s)
        twist = self.current_odom.twist.twist
        base_rad = steering / self.steering_sign
        self.base_deg = math.degrees(base_rad)
        observation = self.history.step(
            heading_error_rad=errors['heading_error_rad'],
            preview_error_m=errors['preview_error_m'],
            reference_curvature_per_m=errors['reference_curvature_per_m'],
            sent_control_rad=self.command_rad,
            previous_residual_rad=math.radians(self.residual.residual),
            speed_mps=math.hypot(twist.linear.x, twist.linear.y),
            yaw_rate_radps=float(twist.angular.z), base_command_rad=base_rad,
            path_features=path_features)
        self.observation_pub.publish(Float64MultiArray(data=[float(x) for x in observation]))
        self.fused_deg = self.base_deg
        if self.compensation_enabled:
            started = time.monotonic()
            try:
                action = float(self.policy.act(observation))
                self.last_inference_s = time.monotonic()-started
                if self.last_inference_s > self.inference_timeout:
                    raise ValueError('SAC inference deadline exceeded')
                self.fused_deg = self.residual.fuse(self.base_deg, action, math.degrees(self.max_steer))
            except Exception as error:
                self.model_error = f'{type(error).__name__}: {error}'
                try:
                    self.policy.close()
                finally:
                    self.policy = None
                raise ValueError('SAC inference failed: '+self.model_error) from error
        self.residual_pub.publish(Float32(data=self.residual.residual))
        return self.steering_sign * math.radians(self.fused_deg)

    def publish_status(self):
        super().publish_status()
        self.rl_status_pub.publish(String(data=json.dumps(dict(
            base_controller='pure_pursuit', reason=self.reason,
            compensation_enabled=self.compensation_enabled, output_enabled=self.output_enabled,
            model_loaded=self.policy is not None, model_error=self.model_error,
            model_backend=self.model_backend, model_protocol=self.model_protocol,
            observation_dim=self.history.window_len * len(self.feature_names),
            window_len=self.history.window_len, feature_order=list(self.feature_names),
            tracking_errors=self.tracking_errors,
            control_history_source='post_safety_command_rad',
            base_deg=self.base_deg, residual_deg=self.residual.residual,
            fused_deg=self.fused_deg, inference_s=self.last_inference_s,
            checkpoint_sha256=getattr(self.policy, 'sha256', None)), allow_nan=False)))

    def destroy_node(self):
        if getattr(self, 'policy', None) is not None:
            self.policy.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = PurePursuitSacNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            if rclpy.ok():
                node.publish_zero(False)
            node.destroy_node()
        rclpy.try_shutdown()
