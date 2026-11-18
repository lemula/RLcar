"""Start only delay relays; no controller or real serial access."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from vehicle_delay.delay_arguments import resolved_delay_file


def generate_launch_description():
    default=os.path.join(get_package_share_directory('vehicle_delay'),'config','delay.yaml')
    def configure(context):
        filename = resolved_delay_file(LaunchConfiguration('params_file').perform(context),
                                      LaunchConfiguration('near_zero_delay').perform(context))
        return [Node(package='vehicle_delay', executable='delay_bridge', name='vehicle_delay',
                     parameters=[filename], output='screen')]
    return LaunchDescription([
        DeclareLaunchArgument('params_file',default_value=default),
        DeclareLaunchArgument('near_zero_delay', default_value='__from_config__'),
        OpaqueFunction(function=configure),
    ])
