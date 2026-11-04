"""Ground-test variant: latched software E-stop with a locally operated hardware E-stop."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from tracking_experiment.launch_support import recorder_action, recording_defaults
from state_receive.launch_support import receiver_action
import yaml


def generate_launch_description():
    share=get_package_share_directory('truck_path_tracking')
    state=get_package_share_directory('state_receive')
    defaults={
        'params_file':os.path.join(share,'config','pure_pursuit_lane_change.yaml'),
        'path_file':os.path.join(share,'path','lane_change_local.yaml'),
        'state_params_file':os.path.join(state,'config','state_receive.yaml'),
        'mocap_ip':'__from_config__','rigid_body_id':'__from_config__',
        'rigid_body_name':'__from_config__','start_state_receive':'true',
        'output_enabled':'false','fixed_throttle':'0.15',
        'start_serial_bridge':'false','serial_dry_run':'true',
        'manual_hardware_estop_ack':'false',
    }
    defaults.update(recording_defaults())
    args={key:LaunchConfiguration(key) for key in defaults}

    def configure(context):
        with open(args['params_file'].perform(context),encoding='utf-8') as stream:
            profile=yaml.safe_load(stream)
        with open(args['state_params_file'].perform(context),encoding='utf-8') as stream:
            source=yaml.safe_load(stream)['mocap_pose_adapter']['ros__parameters']
        pp=profile['pure_pursuit_controller']['ros__parameters']
        safety=profile['tracking_safety_supervisor']['ros__parameters']
        throttle=profile['fixed_throttle_controller']['ros__parameters']
        serial=profile['stm32_serial_bridge']['ros__parameters']
        if not source.get('local_frame_enabled') or not pp.get('use_local_coordinates'):
            raise ValueError('lane-change launch requires local coordinates')
        if args['manual_hardware_estop_ack'].perform(context).lower() != 'true':
            raise ValueError('manual hardware emergency-stop acknowledgement required')
        if not all(safety.get(key) for key in ['require_steering_feedback',
                                              'require_stm32_connection','required_firmware_id']):
            raise ValueError('lane-change launch requires emergency, feedback, connection and firmware gates')
        if not pp.get('require_localization_valid') or not pp.get('require_safety_enabled'):
            raise ValueError('lane-change controller requires localization and safety heartbeats')
        pairs=[
            (pp['odom_topic'],source['local_odom_topic']),
            (pp['localization_valid_topic'],source['local_valid_topic']),
            (pp['local_origin_topic'],source['local_origin_topic']),
            (pp['local_frame_id'],source['local_frame_id']),
            (safety['odom_topic'],source['output_odom_topic']),
            (safety['localization_valid_topic'],source['state_valid_topic']),
            (safety['expected_frame_id'],source['output_frame_id']),
            (pp['raw_steering_topic'],safety['raw_steering_topic']),
            (pp['raw_speed_topic'],safety['raw_speed_topic']),
            (throttle['target_speed_topic'],safety['output_speed_topic']),
            (serial['steering_topic'],safety['output_steering_topic']),
            (serial['throttle_topic'],throttle['throttle_topic']),
        ]
        if any(a!=b for a,b in pairs):
            raise ValueError('lane-change source/controller/execution wiring mismatch')
        common=[args['params_file']]
        return [
            recorder_action(args, odom_topic=source['local_odom_topic'],
                            control_odom_topic=pp['odom_topic'],
                            valid_topic=source['local_valid_topic'],
                            controller_topic='/tracking/controller_status',
                            config_files=[args[k].perform(context) for k in
                                          ['params_file', 'state_params_file']]),
            receiver_action(context,[args['state_params_file']],args,
                            condition=IfCondition(args['start_state_receive'])),
            Node(package='truck_path_tracking',executable='pure_pursuit_controller',
                 name='pure_pursuit_controller',parameters=[*common,{
                     'path_file':ParameterValue(args['path_file'],value_type=str),
                     'output_enabled':ParameterValue(args['output_enabled'],value_type=bool)}],output='screen'),
            Node(package='truck_path_tracking',executable='safety_supervisor',
                 name='tracking_safety_supervisor',parameters=[*common,{'start_enabled':False,'require_emergency_topic':False}],output='screen'),
            Node(package='truck_path_tracking',executable='fixed_throttle_controller',
                 name='fixed_throttle_controller',parameters=[*common,{
                     'fixed_throttle':ParameterValue(args['fixed_throttle'],value_type=float)}],output='screen'),
            Node(package='truck_path_tracking',executable='stm32_serial_bridge',
                 name='stm32_serial_bridge',parameters=[*common,{
                     'dry_run':ParameterValue(args['serial_dry_run'],value_type=bool)}],
                 condition=IfCondition(args['start_serial_bridge']),output='screen'),
        ]

    return LaunchDescription([
        *[DeclareLaunchArgument(k,default_value=v) for k,v in defaults.items()],
        OpaqueFunction(function=configure),
    ])
