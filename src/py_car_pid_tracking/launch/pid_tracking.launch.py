"""Launch PID steering, existing safety and gated fixed throttle; no speed PID."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import yaml
from tracking_experiment.launch_support import recorder_action, recording_defaults
from state_receive.launch_support import receiver_action
from py_car_pid_tracking.controller import PID_GAIN_PARAMETERS
from py_car_pid_tracking.launch_safety import safety_overrides


def generate_launch_description():
    own_share = get_package_share_directory('py_car_pid_tracking')
    truck_share = get_package_share_directory('truck_path_tracking')
    state_share = get_package_share_directory('state_receive')
    defaults = {
        'params_file': os.path.join(own_share, 'config', 'pid_tracking.yaml'),
        'actuation_params_file': os.path.join(truck_share, 'config', 'tracking.yaml'),
        'state_params_file': os.path.join(state_share, 'config', 'state_receive.yaml'),
        'software_estop_test_mode': 'false', 'manual_hardware_estop_ack': 'false',
        'path_file': '__from_config__', 'output_enabled': '__from_config__',
        'odom_topic': '__from_config__', 'localization_valid_topic': '__from_config__',
        'max_pose_age': '__from_config__', 'check_cached_pose_age': '__from_config__',
        'pose_timeout': '__from_config__', 'localization_valid_timeout': '__from_config__',
        'allow_state_hold': '__from_config__',
        'require_safety_enabled': '__from_config__',
        'max_start_distance': '__from_config__', 'max_start_heading_error': '__from_config__',
        'safety_pose_timeout': '__from_config__',
        'safety_localization_valid_timeout': '__from_config__',
        'safety_require_emergency_topic': '__from_config__',
        'serial_steering_topic': '__from_config__', 'serial_throttle_topic': '__from_config__',
        'serial_command_timeout': '__from_config__',
        'fixed_throttle': '__from_config__', 'preview_distance': '__from_config__',
        'max_preview_error': '__from_config__',
        'mocap_ip': '__from_config__', 'rigid_body_id': '__from_config__',
        'rigid_body_name': '__from_config__', 'start_state_receive': 'true',
        'start_fixed_throttle': 'true', 'start_serial_bridge': 'false',
        'serial_dry_run': 'true', 'start_rviz': 'false',
        'rviz_config': os.path.join(truck_share, 'rviz', 'tracking_light.rviz'),
    }
    defaults.update(dict.fromkeys(PID_GAIN_PARAMETERS, '__from_config__'))
    defaults.update(recording_defaults())
    args = {k: LaunchConfiguration(k) for k in defaults}

    def configure(context):
        pid_overrides = {}
        for name, kind in [('path_file', str), ('output_enabled', bool),
                           ('preview_distance', float), ('max_preview_error', float),
                           ('odom_topic', str),
                           ('localization_valid_topic', str), ('max_pose_age', float),
                           ('pose_timeout', float), ('localization_valid_timeout', float),
                           ('check_cached_pose_age', bool), ('allow_state_hold', bool),
                           ('require_safety_enabled', bool), ('max_start_distance', float),
                           ('max_start_heading_error', float),
                           *((name, float) for name in PID_GAIN_PARAMETERS)]:
            resolved = args[name].perform(context)
            if resolved != '__from_config__':
                pid_overrides[name] = ParameterValue(args[name], value_type=kind)
        throttle_overrides = {}
        resolved = args['fixed_throttle'].perform(context)
        if resolved != '__from_config__':
            throttle_overrides['fixed_throttle'] = ParameterValue(args['fixed_throttle'], value_type=float)
        serial_overrides = {'dry_run': ParameterValue(args['serial_dry_run'], value_type=bool)}
        for argument,parameter,kind in [('serial_steering_topic','steering_topic',str),
                                        ('serial_throttle_topic','throttle_topic',str),
                                        ('serial_command_timeout','command_timeout',float)]:
            resolved = args[argument].perform(context)
            if resolved != '__from_config__':
                serial_overrides[parameter] = ParameterValue(args[argument],value_type=kind)
        actuation_params = [args['actuation_params_file'], args['params_file']]
        with open(args['params_file'].perform(context), encoding='utf-8') as stream:
            pid = yaml.safe_load(stream)['pid_tracking_controller']['ros__parameters']
        with open(args['state_params_file'].perform(context), encoding='utf-8') as stream:
            source = yaml.safe_load(stream)['mocap_pose_adapter']['ros__parameters']
        safety_profile = {}
        for filename in ['actuation_params_file', 'params_file']:
            with open(args[filename].perform(context), encoding='utf-8') as stream:
                safety_profile.update((yaml.safe_load(stream) or {}).get(
                    'tracking_safety_supervisor', {}).get('ros__parameters', {}))
        safety_extra = safety_overrides(args['software_estop_test_mode'].perform(context),
            args['manual_hardware_estop_ack'].perform(context), pid, source, safety_profile)
        for name in ('pose_timeout', 'localization_valid_timeout'):
            timeout = args[f'safety_{name}'].perform(context)
            if timeout != '__from_config__':
                safety_extra[name] = float(timeout)
        emergency_required = args['safety_require_emergency_topic']
        if emergency_required.perform(context) != '__from_config__':
            safety_extra['require_emergency_topic'] = ParameterValue(
                emergency_required, value_type=bool)
        local = pid.get('use_local_coordinates', False)
        def resolved(name, fallback):
            value = args[name].perform(context)
            return fallback if value == '__from_config__' else value
        return [
            recorder_action(args,
                odom_topic=source['local_odom_topic' if local else 'output_odom_topic'],
                valid_topic=source['local_valid_topic' if local else 'state_valid_topic'],
                control_odom_topic=resolved('odom_topic', pid['odom_topic']),
                controller_topic='/pid_tracking/status', mode='pid',
                execution_steering_topic=resolved('serial_steering_topic', '/truck/cmd_steering_angle'),
                execution_throttle_topic=resolved('serial_throttle_topic', '/truck/cmd_throttle'),
                config_files=[args[k].perform(context) for k in
                              ['params_file', 'state_params_file', 'actuation_params_file']]),
            receiver_action(context, [args['state_params_file']], args,
                            condition=IfCondition(args['start_state_receive'])),
            Node(package='py_car_pid_tracking', executable='pid_tracker',
                 name='pid_tracking_controller', parameters=[args['params_file'], pid_overrides],
                 output='screen'),
            Node(package='truck_path_tracking', executable='safety_supervisor',
                 name='tracking_safety_supervisor', parameters=[*actuation_params, safety_extra], output='screen'),
            Node(package='truck_path_tracking', executable='fixed_throttle_controller',
                 name='fixed_throttle_controller', parameters=[*actuation_params, throttle_overrides],
                 output='screen', condition=IfCondition(args['start_fixed_throttle'])),
            Node(package='truck_path_tracking', executable='stm32_serial_bridge',
                 name='stm32_serial_bridge', parameters=[*actuation_params, serial_overrides],
                 output='screen', condition=IfCondition(args['start_serial_bridge'])),
            Node(package='rviz2', executable='rviz2', name='pid_tracking_rviz',
                 arguments=['-d', args['rviz_config']], output='screen',
                 condition=IfCondition(args['start_rviz'])),
        ]

    return LaunchDescription([
        *[DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()],
        OpaqueFunction(function=configure),
    ])
