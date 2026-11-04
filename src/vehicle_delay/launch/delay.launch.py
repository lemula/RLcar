"""Start only delay relays; no controller or real serial access."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default=os.path.join(get_package_share_directory('vehicle_delay'),'config','delay.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('params_file',default_value=default),
        Node(package='vehicle_delay',executable='delay_bridge',name='vehicle_delay',
             parameters=[LaunchConfiguration('params_file')],output='screen'),
    ])
