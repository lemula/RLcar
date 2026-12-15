"""Two sampled delay channels with live stop/fault signals outside the buffers."""

import copy
import json
import math
import time

from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from std_msgs.msg import Bool, Float32, String

from .core import CommandSession, DelayLine, DelaySpec, Sample
from .sensor_sample import SteeringFeedback, sensor_sample
from .settings import DEFAULTS, checked_odom_hold_timeout


class VehicleDelayNode(Node):
    def __init__(self):
        super().__init__('vehicle_delay')
        for name, default in DEFAULTS.items():
            self.declare_parameter(name, default)
        self.params = {name:self.get_parameter(name).value for name in DEFAULTS}
        p = self.params
        for name in ['sample_period','input_timeout','max_timer_gap',
                     'execution_timeout','max_abs_steering_rad']:
            if not math.isfinite(p[name]) or p[name] <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if p['sample_period'] > min(p['input_timeout'],p['max_timer_gap'],p['execution_timeout']):
            raise ValueError('sample period exceeds freshness/watchdog budgets')
        self.hold_timeout = checked_odom_hold_timeout(p['odom_hold_timeout'])
        inputs = {self.resolve_topic_name(p[k]) for k in ['state_input_topic','state_valid_input_topic',
                  'steering_input_topic','throttle_input_topic',
                  'controller_valid_topic','safety_enabled_topic','emergency_stop_topic',
                  'goal_reached_topic']}
        outputs = {self.resolve_topic_name(p[k]) for k in ['state_output_topic','speed_output_topic',
                   'state_valid_output_topic','steering_output_topic','throttle_output_topic']}
        if inputs & outputs or len(outputs) != 5:
            raise ValueError('delay inputs/outputs must be distinct; no feedback loops')
        self.state_line = DelayLine(DelaySpec(p['state_lower_steps'],p['state_upper_steps'],
                                              p['state_update_steps'],p['state_seed_scale']))
        self.command = CommandSession(DelaySpec(p['control_lower_steps'],p['control_upper_steps'],
                                                p['control_update_steps'],p['control_seed_scale']),
                                      delay_throttle=p['delay_throttle'])
        self.period = float(p['sample_period'])
        self.timeout = float(p['input_timeout'])
        self.max_state_age = self.timeout + p['state_upper_steps'] * self.period
        self.max_command_age = self.timeout + p['control_upper_steps'] * self.period
        qos = QoSProfile(depth=1)
        self.sensor_sample_pub = None
        if p['sensor_sample_output_topic']:
            topic = self.resolve_topic_name(p['sensor_sample_output_topic'])
            feedback_topics = {self.resolve_topic_name(p[k]) for k in
                               ('sensor_feedback_topic', 'sensor_feedback_valid_topic')}
            if topic in inputs | outputs | feedback_topics:
                raise ValueError('source sensor sample topic must be distinct')
            self.sensor_feedback = SteeringFeedback(
                self, p['sensor_feedback_topic'], p['sensor_feedback_valid_topic'],
                p['sensor_feedback_timeout'], p['sensor_feedback_max_angle'])
            self.sensor_sample_pub = self.create_publisher(String, topic, 32)
        self.odom_pub = self.create_publisher(Odometry,p['state_output_topic'],qos)
        self.speed_pub = self.create_publisher(Float32,p['speed_output_topic'],qos)
        self.state_valid_pub = self.create_publisher(Bool,p['state_valid_output_topic'],qos)
        self.steering_pub = self.create_publisher(Float32,p['steering_output_topic'],qos)
        self.throttle_pub = self.create_publisher(Float32,p['throttle_output_topic'],qos)
        self.status_pub = self.create_publisher(String,'/delay/status',1)
        self.create_subscription(Odometry,p['state_input_topic'],self.state_callback,qos)
        self.create_subscription(Bool,p['state_valid_input_topic'],self.localization_callback,qos)
        self.create_subscription(Float32,p['steering_input_topic'],self.steering_callback,qos)
        self.create_subscription(Float32,p['throttle_input_topic'],self.throttle_callback,qos)
        self.create_subscription(Bool,p['controller_valid_topic'],self.controller_callback,qos)
        self.create_subscription(Bool,p['safety_enabled_topic'],self.safety_callback,qos)
        self.create_subscription(Bool,p['emergency_stop_topic'],self.emergency_callback,qos)
        self.create_subscription(Bool,p['goal_reached_topic'],self.goal_callback,qos)
        self.latest_state = None
        self.last_state_receive = None
        self.last_source_stamp = None
        self.last_source_frame = None
        self.last_released_stamp = None
        self.state_ready = False
        self.state_selected = None
        self.state_sequence = 0
        self.flags = {'localization':False,'controller':False,'safety':False}
        self.flag_times = {name:None for name in self.flags}
        self.emergency_stop = False
        self.goal_reached = False
        self.latest_steering = self.latest_throttle = None
        self.steering_time = self.throttle_time = None
        self.last_executed = None
        self.hold_started = None
        self.last_tick = None
        self.localization_invalid_since = None
        self.localization_history_cleared = False
        self.awaiting_fresh_state = False
        self.localization_recovered_at = None
        self.state_reason = 'waiting for source state'
        self.command_reason = 'waiting for permitted commands'
        self.create_timer(self.period,self.tick)
        self.create_timer(0.5,self.publish_status)

    @staticmethod
    def stamp_ns(message):
        return message.header.stamp.sec * 10**9 + message.header.stamp.nanosec

    def output_pair(self,steering,throttle):
        if rclpy.ok():
            self.steering_pub.publish(Float32(data=float(steering)))
            self.throttle_pub.publish(Float32(data=float(throttle)))

    def stop_commands(self,reason):
        self.last_executed = None
        self.hold_started = None
        self.command.stop()
        self.pause_commands(reason)

    def pause_commands(self,reason):
        self.latest_steering = self.latest_throttle = None
        self.steering_time = self.throttle_time = None
        self.command_reason = reason
        self.output_pair(0.0,0.0)

    def invalidate_state(self,reason):
        if self.localization_invalid_since is not None:
            self.localization_history_cleared = True
        self.state_line.reset()
        self.latest_state = None
        self.last_state_receive = None
        self.last_released_stamp = None
        self.state_selected = None
        self.state_ready = False
        self.state_reason = reason
        if rclpy.ok():
            self.state_valid_pub.publish(Bool(data=False))
        self.stop_commands(reason)

    def state_callback(self,message):
        q = message.pose.pose.orientation
        pos = message.pose.pose.position
        values = (pos.x,pos.y,pos.z,q.x,q.y,q.z,q.w,
                  message.twist.twist.linear.x,message.twist.twist.linear.y,
                  message.twist.twist.angular.z)
        stamp = self.stamp_ns(message)
        age = (self.get_clock().now().nanoseconds - stamp) * 1e-9
        if not all(math.isfinite(v) for v in values):
            self.invalidate_state('non-finite source state')
            return
        norm = math.sqrt(sum(v*v for v in (q.x,q.y,q.z,q.w)))
        if not math.isfinite(norm) or norm < 1e-6 or not -0.05 <= age <= self.timeout:
            self.invalidate_state('invalid quaternion or stale source timestamp')
            return
        if self.last_source_stamp is not None and stamp <= self.last_source_stamp:
            self.invalidate_state('source timestamp is not advancing')
            return
        frame = (message.header.frame_id, message.child_frame_id)
        if self.last_source_frame is not None and frame != self.last_source_frame:
            self.invalidate_state('source odometry frame changed')
        if self.localization_invalid_since is not None and not self.flags['localization']:
            return
        self.last_source_frame = frame
        self.last_source_stamp = stamp
        self.latest_state = copy.deepcopy(message)
        self.last_state_receive = time.monotonic()

    def set_flag(self,name,message):
        self.flags[name] = bool(message.data)
        self.flag_times[name] = time.monotonic()
        if not self.flags[name]:
            if name == 'localization':
                self.invalidate_state('raw localization invalid')
            else:
                self.stop_commands(f'{name} disabled/invalid')

    def localization_callback(self,message):
        now = time.monotonic()
        valid = bool(message.data)
        self.flags['localization'] = valid
        self.flag_times['localization'] = now
        if not valid:
            if self.localization_invalid_since is None:
                self.localization_invalid_since = now
                self.localization_history_cleared = False
            self.latest_state = None
            self.last_state_receive = None
            self.handle_state_gap('raw localization invalid: delay history paused', now)
            return
        if self.localization_invalid_since is not None:
            if now-self.localization_invalid_since > self.timeout:
                if not self.localization_history_cleared:
                    self.invalidate_state('raw localization invalid beyond input timeout')
                self.awaiting_fresh_state = False
            elif not self.localization_history_cleared:
                self.awaiting_fresh_state = True
                self.localization_recovered_at = now
            self.localization_invalid_since = None
            self.localization_history_cleared = False

    def controller_callback(self,message):
        self.set_flag('controller',message)

    def safety_callback(self,message):
        self.set_flag('safety',message)

    def emergency_callback(self,message):
        self.emergency_stop = bool(message.data)
        if self.emergency_stop:
            self.stop_commands('emergency stop')

    def goal_callback(self,message):
        self.goal_reached = bool(message.data)
        if self.goal_reached:
            self.stop_commands('goal reached: immediate stop')

    def steering_callback(self,message):
        value = float(message.data)
        if not math.isfinite(value) or abs(value) > self.params['max_abs_steering_rad']:
            self.stop_commands('invalid source steering')
            return
        self.latest_steering,self.steering_time = value,time.monotonic()

    def throttle_callback(self,message):
        value = float(message.data)
        if not math.isfinite(value) or not 0 < value <= 1.0:
            self.stop_commands('zero/invalid throttle: immediate stop')
            return
        self.latest_throttle,self.throttle_time = value,time.monotonic()

    def flag_fresh(self,name,now):
        stamp = self.flag_times[name]
        return self.flags[name] and stamp is not None and 0 <= now-stamp <= self.timeout

    def state_source_fresh(self,now):
        return (self.latest_state is not None and self.last_state_receive is not None
                and 0 <= now-self.last_state_receive <= self.timeout
                and self.flag_fresh('localization',now)
                and -0.05 <= (self.get_clock().now().nanoseconds
                              - self.stamp_ns(self.latest_state))*1e-9 <= self.timeout)

    def command_inputs_fresh(self, now):
        return (not self.emergency_stop and not self.goal_reached
                and self.flag_fresh('controller', now) and self.flag_fresh('safety', now)
                and self.latest_steering is not None and self.latest_throttle is not None
                and self.steering_time is not None and self.throttle_time is not None
                and 0 <= now - self.steering_time <= self.timeout
                and 0 <= now - self.throttle_time <= self.timeout)

    def can_keep_holding(self, now):
        if (self.last_executed is None or self.last_tick is None
                or not 0 <= now - self.last_tick <= self.params['max_timer_gap']
                or not self.command_inputs_fresh(now)):
            return False
        _, _, captured_at = self.last_executed
        raw_age = (self.get_clock().now().nanoseconds - self.last_source_stamp) * 1e-9
        return (0 <= now - self.hold_started < self.hold_timeout
                and 0 <= now - captured_at <= self.max_command_age
                and -0.05 <= raw_age <= self.timeout + self.hold_timeout)

    def handle_state_gap(self, reason, now, *, reset_on_failure=False):
        self.state_ready = False
        self.state_selected = None
        self.state_reason = reason
        self.state_valid_pub.publish(Bool(data=False))
        if self.hold_timeout and self.last_executed is not None:
            if self.hold_started is None:
                self.hold_started = now
            if self.can_keep_holding(now):
                steering, throttle, captured_at = self.last_executed
                # The current upstream throttle may request a reduction during the gap.
                throttle = min(throttle, self.latest_throttle)
                self.last_executed = (steering, throttle, captured_at)
                self.command_reason = 'holding executed command during odometry gap'
                self.output_pair(steering, throttle)
                return
            self.invalidate_state('odometry hold ended: ' + reason)
        elif reset_on_failure:
            self.invalidate_state(reason)
        else:
            self.pause_commands(reason)

    def tick(self):
        now = time.monotonic()
        gap = self.period if self.last_tick is None else now-self.last_tick
        self.last_tick = now
        if not 0 < gap <= self.params['max_timer_gap']:
            self.invalidate_state('delay timer gap')
            return
        if self.hold_started is not None and not self.can_keep_holding(now):
            self.invalidate_state('odometry hold expired or live gate lost')
            return
        if self.localization_invalid_since is not None and not self.flags['localization']:
            if now-self.localization_invalid_since > self.timeout:
                if not self.localization_history_cleared:
                    self.invalidate_state('raw localization invalid beyond input timeout')
                else:
                    self.pause_commands('raw localization invalid: delay history paused')
            else:
                self.handle_state_gap('raw localization invalid: delay history paused', now)
            return
        if self.awaiting_fresh_state:
            if not self.state_source_fresh(now):
                if now-self.localization_recovered_at > self.timeout:
                    self.invalidate_state('no fresh state after localization recovered')
                    self.awaiting_fresh_state = False
                else:
                    self.handle_state_gap('waiting for fresh state after localization recovered', now)
                return
            self.awaiting_fresh_state = False
        if not self.state_source_fresh(now):
            self.handle_state_gap('raw state/validity receive timeout', now, reset_on_failure=True)
            return
        self.state_sequence += 1
        if self.sensor_sample_pub is not None:
            packet = sensor_sample(
                self.latest_state, self.state_sequence, self.sensor_feedback.snapshot(now))
            self.sensor_sample_pub.publish(String(data=json.dumps(packet, allow_nan=False)))
        self.state_selected = self.state_line.step(
            Sample(self.state_sequence,self.last_state_receive,self.latest_state))
        self.state_ready = self.state_selected is not None
        if self.state_ready:
            message = self.state_selected.value
            stamp = self.stamp_ns(message)
            age = (self.get_clock().now().nanoseconds-stamp)*1e-9
            if not -0.05 <= age <= self.max_state_age:
                if age > self.max_state_age and self.hold_started is not None:
                    self.handle_state_gap('selected delayed state exceeds age budget', now,
                                          reset_on_failure=True)
                else:
                    self.invalidate_state('selected delayed state exceeds age budget')
                return
            if self.last_released_stamp is None or stamp > self.last_released_stamp:
                self.odom_pub.publish(message)  # Original header is retained.
                self.speed_pub.publish(Float32(data=float(message.twist.twist.linear.x)))
                self.last_released_stamp = stamp
            elif stamp < self.last_released_stamp:
                self.invalidate_state('delayed state would move backwards')
                return
            elif self.hold_started is not None:
                self.handle_state_gap('waiting for a newer delayed odometry frame', now)
                return
            # A rising delay can hold one sample; never republish it as new.
            self.state_reason = 'delayed state ready'
        else:
            self.state_reason = 'state buffer warming up'
            if self.hold_started is not None:
                self.handle_state_gap(self.state_reason, now)
                return
        self.state_valid_pub.publish(Bool(data=self.state_ready))
        if not self.state_ready or not self.command_inputs_fresh(now):
            self.stop_commands('live safety/input gate not ready')
            return
        steering,throttle = self.command.step(
            self.latest_steering,self.latest_throttle,now,True)
        if (self.command.selected is not None
                and now-self.command.selected.captured_at > self.max_command_age):
            self.stop_commands('selected delayed command exceeds age budget')
            return
        if self.command.selected is not None and throttle > 0:
            self.hold_started = None
            self.last_executed = (steering, throttle, self.command.selected.captured_at)
        self.command_reason = 'delayed command ready' if self.command.ready else 'command buffer warming up'
        self.output_pair(steering,throttle)

    def publish_status(self):
        now = time.monotonic()
        self.status_pub.publish(String(data=json.dumps({
            'sample_period_s':self.period,
            'state_requested_steps':self.state_line.requested_steps,
            'control_requested_steps':self.command.line.requested_steps,
            'state_requested_delay_s':self.state_line.requested_steps*self.period,
            'control_requested_delay_s':self.command.line.requested_steps*self.period,
            'state_ready':self.state_ready,'command_ready':self.command.ready,
            'state_reason':self.state_reason,'command_reason':self.command_reason,
            'state_source_to_release_age_s':None if self.state_selected is None else now-self.state_selected.captured_at,
            'control_buffer_age_s':None if self.command.selected is None else now-self.command.selected.captured_at,
            'max_delayed_state_age_s':self.max_state_age,
            'max_delayed_command_age_s':self.max_command_age,
            'delay_throttle':self.command.delay_throttle,
            'odom_hold_timeout_s':self.hold_timeout,
            'odom_hold_active':self.hold_started is not None,
            'odom_hold_age_s':None if self.hold_started is None else now-self.hold_started,
            'flags':self.flags,'emergency_stop':self.emergency_stop,'goal_reached':self.goal_reached,
        },allow_nan=False)))


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = VehicleDelayNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.invalidate_state('delay node stopped')
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
