"""Launch only the longitudinal controller and STM32 serial bridge."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    package_share = get_package_share_directory("truck_path_tracking")
    params_file = LaunchConfiguration("params_file")
    start_longitudinal = LaunchConfiguration("start_longitudinal")
    longitudinal_mode = LaunchConfiguration("longitudinal_mode")
    fixed_throttle = LaunchConfiguration("fixed_throttle")
    fixed_throttle_limit = LaunchConfiguration("fixed_throttle_limit")
    start_serial_bridge = LaunchConfiguration("start_serial_bridge")
    serial_dry_run = LaunchConfiguration("serial_dry_run")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=os.path.join(
                    package_share, "config", "tracking.yaml"
                ),
            ),
            DeclareLaunchArgument(
                "start_longitudinal", default_value="true"
            ),
            DeclareLaunchArgument(
                "longitudinal_mode",
                default_value="speed",
                choices=["speed", "throttle"],
                description=(
                    "speed: closed-loop speed PID; "
                    "throttle: fixed throttle gated by cmd_speed"
                ),
            ),
            DeclareLaunchArgument(
                "fixed_throttle",
                default_value="0.0",
                description=(
                    "Fixed forward throttle used only in throttle mode"
                ),
            ),
            DeclareLaunchArgument(
                "fixed_throttle_limit",
                default_value="0.25",
                description=(
                    "Explicit upper limit for fixed-throttle mode"
                ),
            ),
            DeclareLaunchArgument(
                "start_serial_bridge", default_value="false"
            ),
            DeclareLaunchArgument("serial_dry_run", default_value="true"),
            Node(
                package="truck_path_tracking",
                executable="longitudinal_controller",
                name="longitudinal_controller",
                parameters=[params_file],
                output="screen",
                condition=IfCondition(
                    PythonExpression(
                        [
                            "'",
                            start_longitudinal,
                            "'.lower() == 'true' and '",
                            longitudinal_mode,
                            "' == 'speed'",
                        ]
                    )
                ),
            ),
            Node(
                package="truck_path_tracking",
                executable="fixed_throttle_controller",
                name="fixed_throttle_controller",
                parameters=[
                    params_file,
                    {
                        "fixed_throttle": ParameterValue(
                            fixed_throttle, value_type=float
                        ),
                        "max_throttle": ParameterValue(
                            fixed_throttle_limit, value_type=float
                        ),
                    },
                ],
                output="screen",
                condition=IfCondition(
                    PythonExpression(
                        [
                            "'",
                            start_longitudinal,
                            "'.lower() == 'true' and '",
                            longitudinal_mode,
                            "' == 'throttle'",
                        ]
                    )
                ),
            ),
            Node(
                package="truck_path_tracking",
                executable="stm32_serial_bridge",
                name="stm32_serial_bridge",
                parameters=[
                    params_file,
                    {
                        "dry_run": ParameterValue(
                            serial_dry_run, value_type=bool
                        )
                    },
                ],
                output="screen",
                condition=IfCondition(start_serial_bridge),
            ),
        ]
    )
