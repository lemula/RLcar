"""Include the mocap tracking stack with lightweight RViz enabled."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    share = get_package_share_directory("truck_path_tracking")
    return LaunchDescription([
        DeclareLaunchArgument("start_rviz", default_value="true"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(share, "launch", "tracking.launch.py")),
            launch_arguments={
                "start_rviz": LaunchConfiguration("start_rviz"),
            }.items(),
        ),
    ])
