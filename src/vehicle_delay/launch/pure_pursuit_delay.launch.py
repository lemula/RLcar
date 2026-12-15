"""Local-frame Pure Pursuit with sampled state and post-safety command delay.

Preview mode is the default. Raw mocap remains the safety supervisor's input.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from state_receive.launch_support import receiver_action
from tracking_experiment.launch_support import recorder_action, recording_defaults
from vehicle_delay.delay_arguments import resolved_delay_file
from vehicle_delay.launch_support import delay_parameters, read_yaml
from vehicle_delay.pure_pursuit_launch_support import pure_pursuit_overrides


def generate_launch_description():
    own = get_package_share_directory('vehicle_delay')
    truck = get_package_share_directory('truck_path_tracking')
    state = get_package_share_directory('state_receive')
    defaults = {
        'near_zero_delay': '__from_config__',
        'odom_hold_timeout': '1.00',
        'delay_params_file': os.path.join(own, 'config', 'delay.yaml'),
        'params_file': os.path.join(truck, 'config', 'pure_pursuit_lane_change.yaml'),
        'state_params_file': os.path.join(state, 'config', 'state_receive.yaml'),
        'path_file': os.path.join(truck, 'path', 'lane_change_local.yaml'),
        'mocap_ip': '__from_config__',
        'rigid_body_id': '__from_config__',
        'rigid_body_name': '__from_config__',
        'start_state_receive': 'true',
        'output_enabled': 'false',
        'fixed_throttle': '0.15',
        'start_serial_bridge': 'false',
        'serial_dry_run': 'true',
    }
    defaults.update(recording_defaults())
    args = {name: LaunchConfiguration(name) for name in defaults}

    def configure(context):
        profile_path = args['params_file'].perform(context)
        source_path = args['state_params_file'].perform(context)
        delay_path = resolved_delay_file(args['delay_params_file'].perform(context),
                                         args['near_zero_delay'].perform(context),
                                         args['odom_hold_timeout'].perform(context))
        delay = delay_parameters(delay_path)
        wiring = pure_pursuit_overrides(delay, profile_path, source_path)
        # Use the safety-gated fixed throttle directly unless the profile delays throttle.
        serial_wiring = dict(wiring['serial'])
        if not delay['delay_throttle']:
            serial_wiring['throttle_topic'] = delay['throttle_input_topic']
        source = read_yaml(source_path)['mocap_pose_adapter']['ros__parameters']
        pp = read_yaml(profile_path)['pure_pursuit_controller']['ros__parameters']
        common = [profile_path]
        record_args = {**args, 'record_extra_config_file': delay_path}
        return [
            recorder_action(
                record_args, odom_topic=source['local_odom_topic'],
                control_odom_topic=delay['state_output_topic'],
                valid_topic=source['local_valid_topic'],
                controller_topic='/tracking/controller_status',
                mode='pure_pursuit_delay',
                config_files=[profile_path, source_path],
                execution_steering_topic=delay['steering_output_topic'],
                execution_throttle_topic=serial_wiring['throttle_topic']),
            receiver_action(context, [source_path], args,
                            condition=IfCondition(args['start_state_receive'])),
            Node(package='vehicle_delay', executable='delay_bridge',
                 name='vehicle_delay', parameters=[delay_path], output='screen'),
            Node(package='truck_path_tracking', executable='pure_pursuit_controller',
                 name='pure_pursuit_controller', parameters=[*common, {
                     **wiring['controller'],
                     # The relay handles invalid state on the delayed steering path.
                     'check_cached_pose_age': False,
                     'path_file': ParameterValue(args['path_file'], value_type=str),
                     'output_enabled': ParameterValue(args['output_enabled'], value_type=bool),
                 }], output='screen'),
            Node(package='truck_path_tracking', executable='safety_supervisor',
                 name='tracking_safety_supervisor', parameters=[*common, {
                     'start_enabled': False,
                     # Silence is allowed; asserted external stops are still processed.
                     'require_emergency_topic': False,
                 }], output='screen'),
            Node(package='truck_path_tracking', executable='fixed_throttle_controller',
                 name='fixed_throttle_controller', parameters=[*common, {
                     'fixed_throttle': ParameterValue(args['fixed_throttle'], value_type=float),
                 }], output='screen'),
            Node(package='truck_path_tracking', executable='stm32_serial_bridge',
                 name='stm32_serial_bridge', parameters=[*common, {
                     **serial_wiring,
                     'dry_run': ParameterValue(args['serial_dry_run'], value_type=bool),
                 }], condition=IfCondition(args['start_serial_bridge']), output='screen'),
        ]

    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=value)
          for name, value in defaults.items()],
        OpaqueFunction(function=configure),
    ])
