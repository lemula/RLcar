"""Compose delayed PID input/execution, keeping live safety on raw state."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from py_car_pid_tracking.controller import PID_GAIN_PARAMETERS
from tracking_experiment.launch_support import recording_defaults
from vehicle_delay.delay_arguments import resolved_delay_file
from vehicle_delay.launch_support import (
    DELAYED_PID_MAX_PREVIEW_ERROR, delay_parameters, pid_overrides,
)


def generate_launch_description():
    own=get_package_share_directory('vehicle_delay')
    pid=get_package_share_directory('py_car_pid_tracking')
    truck=get_package_share_directory('truck_path_tracking')
    state=get_package_share_directory('state_receive')
    defaults={
        'near_zero_delay':'__from_config__',
        'odom_hold_timeout':'1.00',
        'delay_params_file':os.path.join(own,'config','delay.yaml'),
        'params_file':os.path.join(pid,'config','pid_tracking.yaml'),
        'state_params_file':os.path.join(state,'config','state_receive.yaml'),
        'actuation_params_file':os.path.join(truck,'config','tracking.yaml'),
        'path_file':'__from_config__','output_enabled':'__from_config__',
        'software_estop_test_mode':'false','manual_hardware_estop_ack':'false',
        'fixed_throttle':'__from_config__','preview_distance':'__from_config__',
        'max_preview_error':str(DELAYED_PID_MAX_PREVIEW_ERROR),
        'mocap_ip':'__from_config__','rigid_body_id':'__from_config__',
        'rigid_body_name':'__from_config__','start_state_receive':'true',
        'start_fixed_throttle':'true','start_serial_bridge':'false',
        'serial_dry_run':'true','start_rviz':'false',
        'rviz_config':os.path.join(truck,'rviz','tracking_light.rviz'),
    }
    defaults.update(dict.fromkeys(PID_GAIN_PARAMETERS, '__from_config__'))
    defaults.update(recording_defaults())
    args={key:LaunchConfiguration(key) for key in defaults}

    def configure(context):
        delay_path=resolved_delay_file(args['delay_params_file'].perform(context),
                                       args['near_zero_delay'].perform(context),
                                       args['odom_hold_timeout'].perform(context))
        p=delay_parameters(delay_path)
        wiring=pid_overrides(p,args['params_file'].perform(context),
                             args['state_params_file'].perform(context),
                             args['actuation_params_file'].perform(context),
                             os.path.join(truck, 'config', 'pure_pursuit_lane_change.yaml'))
        delay_arguments = {'delay_params_file', 'near_zero_delay', 'odom_hold_timeout'}
        forwarded = {key: value for key, value in args.items() if key not in delay_arguments}
        forwarded.update(wiring)
        forwarded['record_extra_config_file'] = delay_path
        return [
            Node(package='vehicle_delay',executable='delay_bridge',name='vehicle_delay',
                 parameters=[delay_path],output='screen'),
            IncludeLaunchDescription(PythonLaunchDescriptionSource(
                os.path.join(pid,'launch','pid_tracking.launch.py')),
                launch_arguments=forwarded.items()),
        ]

    return LaunchDescription([
        *[DeclareLaunchArgument(k,default_value=v) for k,v in defaults.items()],
        OpaqueFunction(function=configure),
    ])
