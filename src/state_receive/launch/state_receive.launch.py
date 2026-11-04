"""Launch only motion-capture reception, without vehicle controllers."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration

from state_receive.launch_support import receiver_action


def generate_launch_description():
    defaults = {
        "params_file": os.path.join(get_package_share_directory("state_receive"),
                                    "config", "state_receive.yaml"),
        "mocap_ip": "__from_config__", "rigid_body_id": "__from_config__",
        "rigid_body_name": "__from_config__",
    }
    arguments = {key: LaunchConfiguration(key) for key in defaults}

    def receiver(context):
        return [receiver_action(context, [arguments["params_file"]], arguments)]

    return LaunchDescription([
        *[DeclareLaunchArgument(key, default_value=value)
          for key, value in defaults.items()],
        OpaqueFunction(function=receiver),
    ])
