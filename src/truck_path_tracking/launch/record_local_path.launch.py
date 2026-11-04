"""Record local odometry and its frozen origin; start no localization or control."""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    defaults = dict(odom_topic='/vehicle/local_odometry', frame_id='tracking_local',
                    local_origin_topic='/vehicle/local_origin',
                    output_file=os.path.expanduser('~/RLcar/data/recorded_local_path.yaml'))
    args = {key: LaunchConfiguration(key) for key in defaults}
    return LaunchDescription([
        *[DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()],
        Node(package='truck_path_tracking', executable='trajectory_recorder',
             name='trajectory_recorder', parameters=[os.path.join(
                 get_package_share_directory('truck_path_tracking'), 'config', 'tracking.yaml'),
                 args, {'recording_start_enabled': False}], output='screen'),
    ])
