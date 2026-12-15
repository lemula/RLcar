"""Run the PID-based SAC controller with delayed state and steering."""

import json
from pathlib import Path
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml

from sac_residual_tracking.eth_v2 import PERIOD as ETH_PERIOD, PROTOCOL as ETH_PROTOCOL
from py_car_pid_tracking.controller import PID_GAIN_PARAMETERS
from tracking_experiment.launch_support import recording_defaults
from vehicle_delay.delay_arguments import resolved_delay_file
from vehicle_delay.launch_support import (
    DELAYED_PID_MAX_PREVIEW_ERROR, delay_parameters, pid_overrides, read_yaml,
)


def generate_launch_description():
    own = Path(get_package_share_directory('sac_residual_tracking'))
    relay = Path(get_package_share_directory('vehicle_delay'))
    truck = Path(get_package_share_directory('truck_path_tracking'))
    source = Path(get_package_share_directory('state_receive'))
    defaults = {
        'near_zero_delay': '8,9,8,9', 'odom_hold_timeout': '1.00',
        'delay_params_file': str(relay / 'config' / 'delay.yaml'),
        'params_file': str(own / 'config' / 'sac_tracking.yaml'),
        'state_params_file': str(source / 'config' / 'state_receive.yaml'),
        'actuation_params_file': str(truck / 'config' / 'tracking.yaml'),
        'path_file': '__from_config__', 'preview_distance': '__from_config__',
        'max_preview_error': str(DELAYED_PID_MAX_PREVIEW_ERROR),
        'model_dir': '__from_config__', 'model_backend': 'onnx',
        'compensation_enabled': 'true', 'fixed_throttle': '__from_config__',
        'output_enabled': 'false', 'start_state_receive': 'true',
        'start_serial_bridge': 'false', 'serial_dry_run': 'true',
        'mocap_ip': '__from_config__', 'rigid_body_id': '__from_config__',
        'rigid_body_name': '__from_config__',
    }
    defaults.update(dict.fromkeys(PID_GAIN_PARAMETERS, '__from_config__'))
    defaults.update(recording_defaults())
    args = {name: LaunchConfiguration(name) for name in defaults}

    def configure(context):
        selected = {name: arg.perform(context) for name, arg in args.items()}
        profile = selected['params_file']
        delay_path = resolved_delay_file(selected.pop('delay_params_file'),
                                         selected.pop('near_zero_delay'),
                                         selected.pop('odom_hold_timeout'))
        delay = delay_parameters(delay_path)
        wiring = pid_overrides(
            delay, profile, selected['state_params_file'], selected['actuation_params_file'],
            str(truck / 'config' / 'pure_pursuit_lane_change.yaml'),
            controller_name='sac_tracking_controller',
        )
        document = read_yaml(profile)
        controller = document['sac_tracking_controller']['ros__parameters']
        if controller.get('applied_command_topic', '/truck/cmd_steering_angle') != delay['steering_input_topic']:
            raise ValueError('SAC command history must read the post-safety, pre-delay steering topic')
        # Match the delayed PID tracking and localization limits. Command
        # freshness watchdogs are set separately by the execution chain.
        controller.update(
            odom_topic=wiring['odom_topic'],
            localization_valid_topic=wiring['localization_valid_topic'],
            max_pose_age=float(wiring['max_pose_age']),
            max_preview_error=float(selected.pop('max_preview_error')),
            pose_timeout=float(wiring['pose_timeout']),
            localization_valid_timeout=float(wiring['localization_valid_timeout']),
            check_cached_pose_age=False,
            allow_state_hold=False,
            require_safety_enabled=True,
            max_start_distance=float(wiring['max_start_distance']),
            max_start_heading_error=float(wiring['max_start_heading_error']),
        )
        safety = document['tracking_safety_supervisor']['ros__parameters']
        relay_overrides = {}
        model_dir = selected['model_dir']
        if model_dir == '__from_config__':
            model_dir = controller.get('model_dir', '')
        if model_dir and selected['compensation_enabled'].lower() in {'true', '1'}:
            try:
                model_config = json.loads(
                    (Path(model_dir).expanduser() / 'deployment_config.json').read_bytes())
            except (OSError, ValueError):
                model_config = {}  # The controller reports model load failures.
            if model_config.get('policy_protocol') == ETH_PROTOCOL:
                if abs(delay['sample_period'] - ETH_PERIOD) > 1e-8:
                    raise ValueError('ETH v2 requires 50 ms delay sampling')
                topic = '/delay/vehicle/source_sensor_sample'
                controller['eth_sensor_sample_topic'] = topic
                relay_overrides.update(
                    sensor_sample_output_topic=topic,
                    sensor_feedback_topic=safety['steering_feedback_topic'],
                    sensor_feedback_valid_topic=safety['steering_feedback_valid_topic'],
                    sensor_feedback_timeout=float(safety['feedback_timeout']),
                    sensor_feedback_max_angle=float(safety['max_feedback_abs_angle']),
                )
        safety.update(
            pose_timeout=float(wiring['safety_pose_timeout']),
            localization_valid_timeout=float(wiring['safety_localization_valid_timeout']),
        )
        with tempfile.NamedTemporaryFile(
                mode='w', encoding='utf-8', prefix='rlcar_pid_sac_', suffix='.yaml', delete=False) as stream:
            yaml.safe_dump(document, stream)
            selected['params_file'] = stream.name
        for name in ('serial_steering_topic', 'serial_throttle_topic', 'serial_command_timeout'):
            selected[name] = wiring[name]
        selected['record_extra_config_file'] = delay_path
        return [
            Node(package='vehicle_delay', executable='delay_bridge', name='vehicle_delay',
                 parameters=[delay_path, relay_overrides], output='screen'),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(own / 'launch' / 'sac_tracking.launch.py')),
                launch_arguments=selected.items(),
            ),
        ]

    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=value) for name, value in defaults.items()],
        OpaqueFunction(function=configure),
    ])
