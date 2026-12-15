"""PID + SAC steering before the existing safety and fixed-throttle chain."""
from collections import OrderedDict
from dataclasses import replace
import copy
import json
import math
import time

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy._rclpy_pybind11 import RCLError
from std_msgs.msg import Float32, Float64MultiArray, String

from py_car_pid_tracking.pid_node import PidTrackingNode
from vehicle_delay.sensor_sample import SteeringFeedback, sensor_sample
from .core import ResidualState
from .eth_v2 import PERIOD as ETH_PERIOD, PROTOCOL as ETH_PROTOCOL, SensorFrameEncoder
from .history_target.observations import (
    FEATURE_NAMES as HISTORY_FEATURES, PATH_TARGET_PROTOCOL, path_observation_features,
)


class SacTrackingNode(PidTrackingNode):
    def __init__(self):
        super().__init__('sac_tracking_controller')
        defaults = dict(compensation_enabled=False, model_dir='', model_backend='tensorrt',
                        residual_limit_deg=2.0, residual_step_limit_deg=0.1,
                        applied_command_topic='/truck/cmd_steering_angle',
                        command_feedback_timeout=0.25, inference_timeout_s=0.05,
                        eth_sensor_sample_topic='',
                        eth_steering_feedback_topic='/vehicle/steering_angle',
                        eth_steering_feedback_valid_topic='/vehicle/steering_angle_valid',
                        eth_feedback_timeout=0.35,
                        eth_max_feedback_abs_angle=0.6108652381980153)
        for key, val in defaults.items():
            self.declare_parameter(key, val)
        v = lambda k: self.get_parameter(k).value
        self.compensation_enabled = bool(v('compensation_enabled'))
        self.requested_model_backend = str(v('model_backend'))
        if self.requested_model_backend not in {'tensorrt', 'onnx', 'torch'}:
            raise ValueError('model_backend must be tensorrt, onnx or torch')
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
                from pathlib import Path
                from .history_adapter import HistoryTargetPolicy
                model_dir = str(v('model_dir')) or str(
                    Path(get_package_share_directory('sac_residual_tracking')) /
                    'models' / 'history11_anchor_30k_r4')
                self.policy = HistoryTargetPolicy(
                    model_dir, self.period, self.tracker.settings.preview_distance,
                    self.tracker.settings.steer_limit_deg,
                    self.residual_state.limit, self.residual_state.step,
                    self.requested_model_backend, allow_path_history=True, allow_eth_v2=True)
            except Exception as error:
                self.policy = None
                self.model_error = f'{type(error).__name__}: {error}'
                self.get_logger().error('SAC unavailable; motion inhibited: '+self.model_error)
        self.eth_active = getattr(self.policy, 'protocol', None) == ETH_PROTOCOL
        self.eth_odom = None
        self.eth_encoder = None
        self.eth_encoder_tracker = None
        self.eth_source = None
        self.eth_frames = OrderedDict()
        self.eth_cache_size = math.ceil(self.max_pose_age / self.period) + 4
        self.eth_sequence = 0
        self.eth_feedback = None
        self.eth_topic = str(v('eth_sensor_sample_topic'))
        if self.eth_active:
            if self.eth_topic:
                self.create_subscription(String, self.eth_topic, self.sensor_callback, 32)
            else:
                self.eth_feedback = SteeringFeedback(
                    self, str(v('eth_steering_feedback_topic')),
                    str(v('eth_steering_feedback_valid_topic')),
                    float(v('eth_feedback_timeout')), float(v('eth_max_feedback_abs_angle')))
        self.command_deg, self.command_time = None, None
        self.speed_mps, self.yaw_rate_radps = None, None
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
            self.speed_mps, self.yaw_rate_radps = None, None
            return
        message = copy.deepcopy(message)
        q = message.pose.pose.orientation
        q.x, q.y, q.z, q.w = (x/norm for x in (q.x, q.y, q.z, q.w))
        super().odom_callback(message)
        if self.current_pose is None:
            self.speed_mps, self.yaw_rate_radps = None, None
            return
        twist = message.twist.twist
        velocities = (float(twist.linear.x), float(twist.linear.y),
                      float(twist.angular.z))
        if not all(math.isfinite(value) for value in velocities):
            self.current_pose, self.pose_fault = None, 'non-finite SAC velocity'
            self.speed_mps, self.yaw_rate_radps = None, None
            return
        self.speed_mps = math.hypot(velocities[0], velocities[1])
        self.yaw_rate_radps = velocities[2]
        if self.eth_active and not self.eth_topic:
            self.eth_odom = message

    def sensor_callback(self, message):
        try:
            self.store_sensor_sample(json.loads(message.data))
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            if self.eth_encoder is not None:
                self.eth_encoder.previous_error = None
            self.get_logger().warn(f'ETH v2 source sample rejected: {error}',
                                   throttle_duration_sec=1.0)

    def store_sensor_sample(self, sample):
        if (self.origin_fault or sample['frame'] != self.path_frame
                or sample['child'] != self.expected_child):
            return
        stamp, sequence = sample['stamp_ns'], sample['sequence']
        if type(stamp) is not int or type(sequence) is not int or stamp <= 0:
            raise ValueError('invalid ETH v2 sample stamp or sequence')
        if self.origin is not None and stamp < self.origin.stamp_ns:
            return
        if self.eth_encoder_tracker is not self.tracker:
            self.eth_encoder = SensorFrameEncoder(self.tracker.path)
            self.eth_encoder_tracker = self.tracker
            self.eth_frames.clear()
            self.eth_source = None
        previous = self.eth_source
        if previous is not None and stamp <= previous[0]:
            return
        if (previous is None or sequence != previous[1] + 1
                or not .5 * ETH_PERIOD <= (stamp - previous[0]) * 1e-9 <= 1.5 * ETH_PERIOD):
            self.eth_encoder.previous_error = None
        self.eth_source = stamp, sequence
        wheel = sample['wheel_rad']
        if wheel is None:
            self.eth_encoder.previous_error = None
            return
        x, y = sample['xy']
        q = sample['quaternion']
        norm = math.hypot(*q)
        if not math.isfinite(norm) or norm < 1e-6:
            raise ValueError('invalid ETH v2 source quaternion')
        qx, qy, qz, qw = (v / norm for v in q)
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        vx, vy, yaw_rate = sample['velocity']
        self.eth_frames[stamp] = self.eth_encoder.step(
            x, y, yaw, vx, vy, yaw_rate, wheel / self.steering_sign)
        if len(self.eth_frames) > self.eth_cache_size:
            self.eth_frames.popitem(last=False)

    def observe_eth(self):
        if self.eth_feedback is not None:
            wheel = self.eth_feedback.snapshot(time.monotonic())
            if wheel is None or self.eth_odom is None:
                raise ValueError('ETH v2 is waiting for valid measured steering and odometry')
            self.eth_sequence += 1
            self.store_sensor_sample(sensor_sample(self.eth_odom, self.eth_sequence, wheel))
        packet = None if self.eth_encoder_tracker is not self.tracker else (
            self.eth_frames.get(self.last_source_stamp))
        if packet is None:
            raise ValueError('ETH v2 sensor packet unavailable for selected odometry stamp')
        return self.policy.observe_sensor(packet, self.command_deg)

    def reset_residual(self):
        self.residual_state.reset()
        if self.policy is not None and hasattr(self.policy, 'reset'):
            self.policy.reset()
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
        if self.eth_active:
            observation = self.observe_eth()
        else:
            observation = self.observe_legacy(result)
        self.last_observation = observation
        self.observation_pub.publish(Float64MultiArray(data=[float(x) for x in observation]))
        return self.apply_residual(observation, result)

    def observe_legacy(self, result):
        error = result.error
        if self.speed_mps is None or self.yaw_rate_radps is None:
            raise ValueError('history-target velocity is unavailable')
        history_inputs = {}
        if getattr(self.policy, 'protocol', None) == PATH_TARGET_PROTOCOL:
            if self.last_source_stamp is None:
                raise ValueError('measurement source timestamp is unavailable')
            age_s = max(0., (self.get_clock().now().nanoseconds - self.last_source_stamp) * 1e-9)
            history_inputs['path_features'] = path_observation_features(
                self.tracker.path, error.path_index, age_s)
        return self.policy.observe(
            error.heading_error, error.preview_error, error.ref_curvature,
            math.radians(self.command_deg), math.radians(self.residual_state.residual),
            self.speed_mps, self.yaw_rate_radps, result.steering_rad, **history_inputs)

    def apply_residual(self, observation, result):
        started = time.monotonic()
        try:
            action = float(self.policy.act(observation))
            if not math.isfinite(action):
                raise ValueError('non-finite SAC action')
        except Exception as error:
            self.model_error = f'{type(error).__name__}: {error}'
            try:
                if hasattr(self.policy, 'close'):
                    self.policy.close()
            except Exception as cleanup_error:
                self.get_logger().error('SAC resource cleanup failed: '+str(cleanup_error))
            self.policy = None  # Inference failure requires restart; no silent PID fallback.
            raise ValueError('SAC inference failed: '+self.model_error) from error
        self.last_inference_s = time.monotonic()-started
        if self.last_inference_s > self.inference_timeout:
            self.model_error = 'SAC inference deadline exceeded'
            if hasattr(self.policy, 'close'):
                try:
                    self.policy.close()
                except Exception as cleanup_error:
                    self.get_logger().error('SAC resource cleanup failed: '+str(cleanup_error))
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
            model_protocol=getattr(self.policy, 'protocol', 'history_target'),
            model_backend=self.requested_model_backend,
            onnx_sha256=getattr(self.policy, 'onnx_sha256', None),
            engine_sha256=getattr(self.policy, 'engine_sha256', None),
            feature_order=list(getattr(self.policy, 'feature_names', HISTORY_FEATURES)),
            window_len=getattr(self.policy, 'window_len', 24),
            observation_dim=getattr(self.policy, 'obs_dim', 264),
            control_history_source='post_safety_command_rad',
            sensor_sample_source=(self.eth_topic or 'local_50ms_sample') if self.eth_active else None,
            pid_gains=self.tracker.settings.gains,
            base_deg=self.last_base_deg, residual_deg=self.residual_state.residual,
            fused_deg=self.last_fused_deg, inference_s=self.last_inference_s,
            path_frame=self.path_frame, origin_fault=self.origin_fault,
            goal_reached=bool(self.tracker.goal_reached),
            local_origin=None if self.origin is None else self.origin.as_dict(),
        ), allow_nan=False)))

    def destroy_node(self):
        if getattr(self, 'policy', None) is not None and hasattr(self.policy, 'close'):
            try:
                self.policy.close()
            except Exception as error:
                self.get_logger().error('SAC resource cleanup failed: '+str(error))
        return super().destroy_node()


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
