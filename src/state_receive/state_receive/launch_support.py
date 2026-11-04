"""Build receiver actions with explicit, typed CLI overrides."""

from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def receiver_action(context, parameter_files, arguments, condition=None):
    overrides = {}
    for argument, parameter, converter in (
            ("mocap_ip", "server_ip", str),
            ("rigid_body_id", "rigid_body_id", int),
            ("rigid_body_name", "rigid_body_name", str)):
        resolved = arguments[argument].perform(context)
        if resolved != "__from_config__":
            overrides[parameter] = (ParameterValue(resolved, value_type=str)
                                    if converter is str else converter(resolved))
    return Node(package="state_receive", executable="state_receive_node",
                name="mocap_pose_adapter", parameters=[*parameter_files, overrides],
                condition=condition, output="screen")
