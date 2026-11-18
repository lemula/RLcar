"""Passive ROS experiment recorder with durable CSV and background plots."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from nav_msgs.msg import Odometry, Path as PathMessage
from std_msgs.msg import Bool, Float32, String
from std_srvs.srv import Trigger

from .core import atomic_json, project, render


class ExperimentRecorder(Node):
    def __init__(self):
        super().__init__('tracking_experiment_recorder')
        defaults = {
            'results_root': '/home/orin24/RLcar/results', 'sample_rate': 30.,
            'state_timeout_s': .25, 'signal_timeout_s': .35,
            'checkpoint_interval_s': 30., 'max_plot_samples': 60000,
            'mode': 'pure_pursuit', 'config_files': [''], 'extra_config_file': '',
            'odom_topic': '/vehicle/local_odometry', 'control_odom_topic': '',
            'localization_valid_topic': '/vehicle/localization_valid_local',
            'controller_status_topic': '/tracking/controller_status',
            'execution_steering_topic': '/truck/cmd_steering_angle',
            'execution_throttle_topic': '/truck/cmd_throttle',
        }
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        self.settings = {key: self.get_parameter(key).value for key in defaults}
        for key in ['sample_rate', 'state_timeout_s', 'signal_timeout_s', 'checkpoint_interval_s']:
            if not math.isfinite(self.settings[key]) or self.settings[key] <= 0:
                raise ValueError(key+' must be finite and positive')
        if self.settings['max_plot_samples'] < 2:
            raise ValueError('max_plot_samples must be at least 2')
        name = datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid.uuid4().hex[:8]
        self.directory = Path(self.settings['results_root']).expanduser()/name
        self.directory.mkdir(parents=True, exist_ok=False)
        self.started = time.monotonic()
        self.cache, self.received, self.paths, self.path_frames = {}, {}, {}, {}
        self.current_reference = None
        self.rows = deque(maxlen=self.settings['max_plot_samples'])
        self.events = deque(maxlen=100)
        self.stops = []
        self.enabled = None
        self.total_samples = self.active_samples = self.metric_samples = 0
        self.sum_cte2 = self.max_cte = self.max_speed = 0.
        self.flush_time = self.checkpoint_time = self.started
        self.export_due = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='experiment_export')
        self.future = None
        self.closed = False
        self.csv_file = (self.directory/'tracking.csv').open('w', newline='', encoding='utf-8')
        self.event_file = (self.directory/'events.jsonl').open('w', encoding='utf-8')
        self.writer = None
        configs = {}
        for filename in [*self.settings['config_files'], self.settings['extra_config_file']]:
            if filename:
                try:
                    configs[filename] = Path(filename).read_text(encoding='utf-8')
                except OSError as error:
                    configs[filename] = {'read_error': str(error)}
        atomic_json(self.directory/'metadata.json', {
            'schema_version': 1, 'started_at': datetime.now(timezone.utc).isoformat(),
            'settings': self.settings, 'config_snapshots': configs,
            'units': {'position': 'm', 'speed': 'm/s', 'angles': 'rad', 'throttle': 'normalized'},
            'sampling': 'Latest received values at sample_rate; age columns identify asynchronous data.',
            'metrics': 'Active, fresh, localization-valid, frame-matched samples only. '
                       'Geometric errors computed from nearest reference segment; preview error is PID output.',
        })
        self.subscriptions_owned = []
        self.subscribe(Odometry, self.settings['odom_topic'], 'odom')
        if self.settings['control_odom_topic']:
            self.subscribe(Odometry, self.settings['control_odom_topic'], 'control_odom')
        for key, topic in {
            'localization_valid': self.settings['localization_valid_topic'],
            'raw_localization_valid': '/vehicle/localization_valid',
            'controller_valid': '/tracking/controller_valid',
            'safety_enabled': '/tracking/safety_enabled',
            'feedback_valid': '/vehicle/steering_angle_valid',
            'connected': '/truck/stm32_connected',
        }.items():
            self.subscribe(Bool, topic, key)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.subscribe(Bool, '/tracking/software_emergency_stop', 'software_estop', latched)
        self.subscribe(Bool, '/tracking/goal_reached', 'goal_reached')
        self.subscribe(String, '/vehicle/local_origin', 'origin', latched)
        self.subscriptions_owned.append(self.create_subscription(
            PathMessage, '/tracking/reference_path', self.path_callback, latched))
        for key, topic in {
            'raw_steering_rad': '/tracking/raw_steering_angle',
            'command_steering_rad': '/truck/cmd_steering_angle',
            'execution_steering_rad': self.settings['execution_steering_topic'],
            'measured_steering_rad': '/vehicle/steering_angle',
            'command_throttle': '/truck/cmd_throttle',
            'execution_throttle': self.settings['execution_throttle_topic'],
            'command_speed_mps': '/truck/cmd_speed',
            'preview_error_m': '/pid_tracking/preview_error',
            'controller_heading_error_rad': '/pid_tracking/heading_error',
        }.items():
            self.subscribe(Float32, topic, key)
        for key, topic in {
            'controller': self.settings['controller_status_topic'],
            'safety': '/tracking/safety_status', 'stm32': '/truck/stm32_status',
            'mocap': '/mocap/status',
        }.items():
            self.subscribe(String, topic, key)
        # Preserve transient reasons and per-node trace paths in each experiment.
        self.subscriptions_owned.append(self.create_subscription(
            String, '/diagnostics/pipeline_events', self.pipeline_event, 100))
        self.subscriptions_owned.append(self.create_subscription(
            String, '/diagnostics/pipeline_status', self.pipeline_status, 20))
        self.pipeline_paths = {}
        self.create_timer(1./self.settings['sample_rate'], self.sample)
        self.create_service(Trigger, '/tracking_experiment/export', self.export_service)
        self.event('recorder_started', {'directory': str(self.directory)})
        self.sample()
        self.get_logger().info('CSV and plots: '+str(self.directory))

    def pipeline_event(self, message):
        try:
            value = json.loads(message.data)
            if isinstance(value, dict):
                self.event('pipeline_event', value)
        except (ValueError, TypeError):
            pass

    def pipeline_status(self, message):
        try:
            value = json.loads(message.data)
            key = (value['component'], value['pid'])
            if self.pipeline_paths.get(key) != value['path']:
                self.pipeline_paths[key] = value['path']
                self.event('pipeline_trace', value)
        except (ValueError, TypeError, KeyError):
            pass

    def subscribe(self, cls, topic, key, qos=20):
        self.subscriptions_owned.append(self.create_subscription(
            cls, topic, lambda message: self.observe(key, message), qos))

    def event(self, kind, data):
        record = {'elapsed_s': time.monotonic()-self.started,
                  'utc': datetime.now(timezone.utc).isoformat(),
                  'ros_time_ns': self.get_clock().now().nanoseconds,
                  'kind': kind, 'data': data}
        self.event_file.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
        self.event_file.flush()
        self.events.append(record)
        return record

    def observe(self, key, message):
        if key in ('odom', 'control_odom'):
            pose, twist = message.pose.pose, message.twist.twist
            q = pose.orientation
            norm = math.hypot(q.x, q.y, q.z, q.w)
            numbers = (pose.position.x, pose.position.y, twist.linear.x, twist.linear.y,
                       q.x, q.y, q.z, q.w)
            if not all(math.isfinite(v) for v in numbers) or norm < 1e-9:
                self.event('invalid_'+key, {'reason': 'non-finite pose/twist or invalid quaternion'})
                self.received.pop(key, None)
                return
            x, y, z, w = (v/norm for v in (q.x, q.y, q.z, q.w))
            value = {'x': pose.position.x, 'y': pose.position.y,
                     'yaw': math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)),
                     'speed': math.hypot(twist.linear.x, twist.linear.y),
                     'frame': message.header.frame_id, 'child': message.child_frame_id,
                     'stamp_ns': message.header.stamp.sec*10**9+message.header.stamp.nanosec}
        else:
            value = message.data
            if isinstance(message, String):
                try:
                    def reject_constant(text):
                        raise ValueError('non-finite JSON number: '+text)
                    value = json.loads(value, parse_constant=reject_constant)
                    if not isinstance(value, dict):
                        raise ValueError('expected JSON object')
                except (ValueError, TypeError):
                    self.event('invalid_json', {'topic_key': key, 'text': message.data[:1000]})
                    return
            if isinstance(message, Float32) and not math.isfinite(value):
                self.received.pop(key, None)
                return
        previous = self.cache.get(key)
        self.cache[key], self.received[key] = value, time.monotonic()
        if isinstance(message, Bool) and previous != value:
            self.event(key, {'value': value})
        elif key in ('controller', 'safety', 'mocap'):
            fields = ('reason', 'last_automatic_stop', 'origin_fault')
            if previous is None or any(previous.get(k) != value.get(k) for k in fields):
                self.event(key+'_status', value)
        elif key == 'origin' and previous != value:
            self.event('local_origin', value)
        if key == 'safety_enabled':
            if self.enabled is True and not value:
                stop = self.event('tracking_stopped', {
                    'controller': self.cache.get('controller'), 'safety': self.cache.get('safety'),
                    'recent_events': [e for e in list(self.events)[-20:]
                                      if e['kind'] != 'tracking_stopped'
                                      if time.monotonic()-self.started-e['elapsed_s'] < 1.0]})
                self.stops.append(stop)
                self.flush(durable=True)
                self.export_due = time.monotonic()+1.
            self.enabled = value
        if key == 'goal_reached' and value and previous is not True:
            self.export_due = time.monotonic()+1.

    def path_callback(self, message):
        points = []
        for pose in message.poses:
            p = pose.pose.position
            if not math.isfinite(p.x) or not math.isfinite(p.y):
                self.event('invalid_reference_path', {'frame': message.header.frame_id})
                return
            points.append([float(p.x), float(p.y)])
        if len(points) < 2:
            return
        key = message.header.frame_id+'|'+hashlib.sha256(
            json.dumps(points).encode()).hexdigest()[:10]
        if key not in self.paths:
            self.paths[key], self.path_frames[key] = points, message.header.frame_id
            atomic_json(self.directory/'reference_paths.json', {
                key: {'frame_id': self.path_frames[key], 'xy_m': points}
                for key, points in self.paths.items()})
            with (self.directory/'reference_path.csv').open('a', newline='', encoding='utf-8') as fp:
                writer = csv.writer(fp)
                if fp.tell() == 0:
                    writer.writerow(['reference_id', 'frame_id', 'index', 'x_m', 'y_m'])
                writer.writerows([key, message.header.frame_id, i, p[0], p[1]]
                                 for i, p in enumerate(points))
            self.event('reference_path', {'reference_id': key, 'points': len(points)})
        self.current_reference = key

    def age(self, key):
        return None if key not in self.received else time.monotonic()-self.received[key]

    def fresh(self, key, timeout=None):
        age = self.age(key)
        return age is not None and age <= (timeout or self.settings['signal_timeout_s'])

    def sample(self):
        row = {'elapsed_s': time.monotonic()-self.started,
               'ros_time_ns': self.get_clock().now().nanoseconds,
               'frame_id': '', 'reference_id': self.current_reference,
               'odom_stamp_ns': None, 'odom_age_s': self.age('odom'), 'source_age_s': None,
               'x_m': None, 'y_m': None, 'yaw_rad': None, 'speed_mps': None,
               'state_usable': False, 'cross_track_error_m': None,
               'heading_error_rad': None, 'reference_x_m': None, 'reference_y_m': None,
               'control_x_m': None, 'control_y_m': None, 'control_frame_id': '',
               'control_odom_age_s': self.age('control_odom')}
        odom = self.cache.get('odom')
        if odom:
            row.update(frame_id=odom['frame'], odom_stamp_ns=odom['stamp_ns'],
                       x_m=odom['x'], y_m=odom['y'], yaw_rad=odom['yaw'], speed_mps=odom['speed'],
                       source_age_s=(row['ros_time_ns']-odom['stamp_ns'])*1e-9)
            row['state_usable'] = bool(
                self.fresh('odom', self.settings['state_timeout_s']) and
                -.05 <= row['source_age_s'] <= self.settings['state_timeout_s'] and
                self.fresh('localization_valid') and self.cache.get('localization_valid') and
                odom['child'] == 'rear_axle' and
                self.path_frames.get(self.current_reference) == odom['frame'])
        control = self.cache.get('control_odom')
        if control:
            row.update(control_x_m=control['x'], control_y_m=control['y'],
                       control_frame_id=control['frame'])
        for key in ['localization_valid', 'raw_localization_valid', 'controller_valid',
                    'safety_enabled', 'feedback_valid', 'connected', 'software_estop', 'goal_reached',
                    'raw_steering_rad', 'command_steering_rad', 'execution_steering_rad',
                    'measured_steering_rad', 'command_throttle', 'execution_throttle',
                    'command_speed_mps', 'preview_error_m', 'controller_heading_error_rad']:
            row[key] = self.cache.get(key) if self.fresh(key) else None
            row[key+'_age_s'] = self.age(key)
        for key in ['controller', 'safety', 'mocap']:
            row[key+'_reason'] = self.cache.get(key, {}).get('reason')
            row[key+'_status_age_s'] = self.age(key)
        stm32 = self.cache.get('stm32', {}) if self.fresh('stm32') else {}
        for key in ['throttle', 'drive', 'control_steering_deg', 'sensor_steering_deg']:
            row['stm32_'+key] = stm32.get(key)
        pwm = stm32.get('pwm')
        row['stm32_drive_pwm_us'] = pwm[2] if isinstance(pwm, list) and len(pwm) > 2 else None
        row['stm32_age_s'] = self.age('stm32')
        if row['state_usable']:
            result = project(odom['x'], odom['y'], odom['yaw'], self.paths[self.current_reference])
            if result:
                (row['cross_track_error_m'], row['heading_error_rad'], row['reference_x_m'],
                 row['reference_y_m'], _) = result
        if not row['state_usable'] or row['safety_enabled'] is not True:
            row['preview_error_m'] = None
        if self.writer is None:
            self.writer = csv.DictWriter(self.csv_file, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.rows.append(row)
        self.total_samples += 1
        if row['safety_enabled'] is True:
            self.active_samples += 1
            if row['cross_track_error_m'] is not None:
                self.metric_samples += 1
                self.sum_cte2 += row['cross_track_error_m']**2
                self.max_cte = max(self.max_cte, abs(row['cross_track_error_m']))
                self.max_speed = max(self.max_speed, row['speed_mps'])
        now = time.monotonic()
        if now-self.flush_time >= 1.:
            self.flush()
        if ((self.export_due is not None and now >= self.export_due) or
                now-self.checkpoint_time >= self.settings['checkpoint_interval_s']):
            if self.future is None or self.future.done():
                self.request_export('checkpoint_or_stop')
                self.export_due = None

    def flush(self, durable=False):
        self.csv_file.flush()
        self.event_file.flush()
        if durable:
            os.fsync(self.csv_file.fileno())
            os.fsync(self.event_file.fileno())
        self.flush_time = time.monotonic()

    def snapshot(self, cause):
        return {'schema_version': 1, 'export_cause': cause,
                'updated_at': datetime.now(timezone.utc).isoformat(),
                'total_samples': self.total_samples, 'active_samples': self.active_samples,
                'metric_samples': self.metric_samples,
                'cross_track_rmse_m': math.sqrt(self.sum_cte2/self.metric_samples)
                if self.metric_samples else None,
                'max_abs_cross_track_error_m': self.max_cte if self.metric_samples else None,
                'max_active_valid_speed_mps': self.max_speed if self.metric_samples else None,
                'plot_sample_limit': self.settings['max_plot_samples'],
                'plot_history_truncated': self.total_samples > len(self.rows),
                'stop_events': list(self.stops),
                'last_automatic_stop': self.cache.get('safety', {}).get('last_automatic_stop'),
                'last_controller_status': self.cache.get('controller'),
                'last_safety_status': self.cache.get('safety'),
                'note': 'CSV is complete. Event order is local receipt order; '
                        'tracking_stopped snapshots may lag the trigger. '
                        'Only safety.last_automatic_stop reports a source-latched automatic cause.'}

    def write_artifacts(self, rows, paths, summary):
        try:
            render(self.directory, rows, paths)
            summary['plots_exported'] = True
        except Exception as error:
            summary['plots_exported'] = False
            summary['plot_error'] = repr(error)
        atomic_json(self.directory/'summary.json', summary)

    def request_export(self, cause):
        self.flush(durable=True)
        if self.future is not None and not self.future.done():
            self.export_due = time.monotonic()+1.
            return
        self.future = self.pool.submit(self.write_artifacts, list(self.rows),
                                       dict(self.paths), self.snapshot(cause))
        self.checkpoint_time = time.monotonic()

    def export_service(self, request, response):
        del request
        self.request_export('manual_export')
        response.success = True
        response.message = 'Export scheduled: '+str(self.directory)
        return response

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.flush(durable=True)
        self.pool.shutdown(wait=True)
        self.write_artifacts(list(self.rows), dict(self.paths), self.snapshot('shutdown'))
        self.csv_file.close()
        self.event_file.close()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ExperimentRecorder()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()
