"""PID + SAC steering before the existing safety and fixed-throttle chain."""
from dataclasses import replace
import copy
import json
import math
import time

import rclpy
from rclpy._rclpy_pybind11 import RCLError
from std_msgs.msg import Float32, Float64MultiArray, String

from py_car_pid_tracking.pid_node import PidTrackingNode
from .core import FEATURES, ResidualState


class SacTrackingNode(PidTrackingNode):
    def __init__(self):
        super().__init__('sac_tracking_controller')
        defaults = dict(compensation_enabled=False, checkpoint_path='', training_config_path='',
                        residual_limit_deg=2.0, residual_step_limit_deg=0.1,
                        applied_command_topic='/truck/cmd_steering_angle',
                        command_feedback_timeout=0.25, inference_timeout_s=0.05)
        for key, val in defaults.items():
            self.declare_parameter(key, val)
        v = lambda k: self.get_parameter(k).value
        self.compensation_enabled = bool(v('compensation_enabled'))
        self.residual_state = ResidualState(float(v('residual_limit_deg')),
                                             float(v('residual_step_limit_deg')))
        self.command_timeout = float(v('command_feedback_timeout'))
        self.inference_timeout = float(v('inference_timeout_s'))
        if not all(math.isfinite(x) and x > 0 for x in (self.command_timeout, self.inference_timeout)):
            raise ValueError('SAC timeouts must be finite and positive')
        self.policy = None
        self.model_error = None
        if self.compensation_enabled:
            try:
                from .policy import SacPolicy
                self.policy = SacPolicy(str(v('checkpoint_path')), str(v('training_config_path')), self.period)
                if (self.residual_state.limit > self.policy.action_limit or
                        self.residual_state.step > self.policy.step_limit):
                    raise ValueError('deployment residual bounds exceed training bounds')
            except Exception as error:
                self.policy = None
                self.model_error = f'{type(error).__name__}: {error}'
                self.get_logger().error('SAC unavailable; motion inhibited: '+self.model_error)
        self.command_deg, self.command_time = None, None
        self.last_tracker = self.tracker
        self.last_base_deg = self.last_fused_deg = self.last_inference_s = 0.0
        self.last_observation = None
        self.rl_status_pub = self.create_publisher(String, '/sac_tracking/status', 10)
        self.observation_pub = self.create_publisher(Float64MultiArray, '/sac_tracking/observation', 10)
        self.residual_pub = self.create_publisher(Float32, '/sac_tracking/residual_deg', 10)
        self.create_subscription(Float32, str(v('applied_command_topic')), self.command_callback, 1)

    def command_callback(self, message):
        command = math.degrees(float(message.data)/self.steering_sign)
        if not math.isfinite(command) or abs(command) > self.tracker.settings.steer_limit_deg+1e-4:
            self.command_deg, self.command_time = None, None
            return
        self.command_deg, self.command_time = command, time.monotonic()

    def odom_callback(self, message):
        # Normalize robustly before the inherited PID parser squares components.
        q = message.pose.pose.orientation
        norm = math.hypot(q.x, q.y, q.z, q.w)
        if not math.isfinite(norm) or norm < 1e-6:
            self.current_pose, self.pose_fault = None, 'invalid SAC pose quaternion'
            return
        message = copy.deepcopy(message)
        q = message.pose.pose.orientation
        q.x, q.y, q.z, q.w = (x/norm for x in (q.x, q.y, q.z, q.w))
        super().odom_callback(message)

    def reset_residual(self):
        self.residual_state.reset()
        self.last_observation = None
        self.last_base_deg = self.last_fused_deg = self.last_inference_s = 0.0

    def safety_callback(self, message):
        if self.safety_enabled != bool(message.data):
            self.reset_residual()
        super().safety_callback(message)

    def control_loop(self):
        if self.tracker is not self.last_tracker:
            self.reset_residual()
            self.last_tracker = self.tracker
        super().control_loop()
        if self.reason not in {'tracking', 'goal_reached', 'preview_only: motion output disabled'}:
            self.reset_residual()

    def transform_tracking_result(self, result, dt, active):
        del active
        if result.goal_reached:
            self.reset_residual()
            return result
        self.last_base_deg = math.degrees(result.steering_rad)
        self.last_fused_deg = self.last_base_deg
        if not self.compensation_enabled:
            return result
        if self.policy is None:
            raise ValueError('SAC model unavailable: '+str(self.model_error))
        if not 0 < dt <= 1.5*self.period:
            raise ValueError('SAC sample interval exceeds training budget')
        if self.command_time is None or not 0 <= time.monotonic()-self.command_time <= self.command_timeout:
            raise ValueError('post-safety steering command missing or stale')
        error = result.error
        observation = self.residual_state.observation(error.heading_error, error.preview_error,
                                                       self.command_deg, error.ref_curvature)
        self.last_observation = observation
        self.observation_pub.publish(Float64MultiArray(data=[float(x) for x in observation]))
        started = time.monotonic()
        try:
            action = float(self.policy.act(observation))
            if not math.isfinite(action):
                raise ValueError('non-finite SAC action')
        except Exception as error:
            self.model_error = f'{type(error).__name__}: {error}'
            self.policy = None  # Inference failure requires restart; no silent PID fallback.
            raise ValueError('SAC inference failed: '+self.model_error) from error
        self.last_inference_s = time.monotonic()-started
        if self.last_inference_s > self.inference_timeout:
            self.model_error = 'SAC inference deadline exceeded'
            self.policy = None
            raise ValueError(self.model_error)
        fused = self.residual_state.fuse(self.last_base_deg, action, self.tracker.settings.steer_limit_deg)
        self.last_fused_deg = fused
        self.residual_pub.publish(Float32(data=self.residual_state.residual))
        return replace(result, steering_rad=math.radians(fused))

    def reload_path(self, request, response):
        response = super().reload_path(request, response)
        if response.success:
            self.reset_residual()
            self.command_deg, self.command_time = None, None
        return response

    def publish_status(self):
        super().publish_status()
        self.rl_status_pub.publish(String(data=json.dumps(dict(
            reason=self.reason, output_enabled=self.output_enabled,
            compensation_enabled=self.compensation_enabled,
            model_loaded=self.policy is not None, model_error=self.model_error,
            checkpoint_sha256=getattr(self.policy, 'sha256', None),
            feature_order=FEATURES, window_len=8, observation_dim=56,
            control_history_source='post_safety_command_deg',
            base_deg=self.last_base_deg, residual_deg=self.residual_state.residual,
            fused_deg=self.last_fused_deg, inference_s=self.last_inference_s,
            path_frame=self.path_frame, origin_fault=self.origin_fault,
            goal_reached=bool(self.tracker.goal_reached),
            local_origin=None if self.origin is None else self.origin.as_dict(),
        ), allow_nan=False)))


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SacTrackingNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except RCLError:
        if rclpy.ok(): raise
    finally:
        if node is not None:
            try:
                node.publish_zero()
            except RCLError:
                if rclpy.ok(): raise
            finally:
                node.destroy_node()
        rclpy.try_shutdown()
