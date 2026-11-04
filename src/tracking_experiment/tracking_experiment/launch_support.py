"""Shared passive recorder action for existing controller launch entries."""

from launch.conditions import IfCondition
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def recording_defaults():
    return {'record_experiment': 'true', 'results_root': '/home/orin24/RLcar/results',
            'record_sample_rate': '30.0', 'record_extra_config_file': ''}


def recorder_action(arguments, *, odom_topic, valid_topic, controller_topic,
                    control_odom_topic='', mode='pure_pursuit', config_files=None,
                    execution_steering_topic='/truck/cmd_steering_angle',
                    execution_throttle_topic='/truck/cmd_throttle'):
    return Node(package='tracking_experiment', executable='experiment_recorder',
                name='tracking_experiment_recorder', output='screen', sigterm_timeout='20',
                condition=IfCondition(arguments['record_experiment']), parameters=[{
                    'results_root': ParameterValue(arguments['results_root'], value_type=str),
                    'sample_rate': ParameterValue(arguments['record_sample_rate'], value_type=float),
                    'odom_topic': odom_topic, 'control_odom_topic': control_odom_topic,
                    'localization_valid_topic': valid_topic,
                    'controller_status_topic': controller_topic, 'mode': mode,
                    'config_files': config_files or [''],
                    'extra_config_file': ParameterValue(arguments['record_extra_config_file'], value_type=str),
                    'execution_steering_topic': execution_steering_topic,
                    'execution_throttle_topic': execution_throttle_topic,
                }])
