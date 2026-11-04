"""Launch LuMo localization and tracking without LiDAR or FAST-LIO."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import yaml
from tracking_experiment.launch_support import recorder_action, recording_defaults
from state_receive.launch_support import receiver_action


def generate_launch_description():
    share = get_package_share_directory("truck_path_tracking")
    defaults = {
        "params_file": os.path.join(share, "config", "tracking.yaml"),
        "path_file": os.path.join(share, "path", "example_path.yaml"),
        "recording_file": "/home/orin24/RLcar/data/recorded_path.yaml",
        "state_params_file": os.path.join(
            get_package_share_directory("state_receive"),
            "config", "state_receive.yaml"),
        "mocap_ip": "__from_config__", "rigid_body_id": "__from_config__",
        "rigid_body_name": "__from_config__",
        "start_state_receive": "true", "start_tracking": "true",
        "start_recorder": "false", "start_longitudinal": "true",
        "longitudinal_mode": "speed", "fixed_throttle": "0.0",
        "fixed_throttle_limit": "0.20", "start_serial_bridge": "false",
        "serial_dry_run": "true", "start_rviz": "false",
        "rviz_config": os.path.join(share, "rviz", "tracking_light.rviz"),
    }
    defaults.update(recording_defaults())
    args = {key: LaunchConfiguration(key) for key in defaults}
    actions = [DeclareLaunchArgument(
        key, default_value=value,
        **({"choices": ["speed", "throttle"]}
           if key == "longitudinal_mode" else {}))
        for key, value in defaults.items()]

    def node(executable, name=None, extra=None, condition=None):
        return Node(
            package="truck_path_tracking", executable=executable,
            name=name or executable, output="screen",
            parameters=[args["params_file"]] + ([extra] if extra else []),
            condition=condition,
        )

    def mocap_node(context):
        with open(args['params_file'].perform(context), encoding='utf-8') as stream:
            profile = yaml.safe_load(stream)['pure_pursuit_controller']['ros__parameters']
        odom = profile.get('odom_topic', '/vehicle/odometry')
        valid = profile.get('localization_valid_topic', '/vehicle/localization_valid')
        return [recorder_action(args, odom_topic=odom, valid_topic=valid,
                                controller_topic='/tracking/controller_status',
                                config_files=[args[k].perform(context) for k in
                                              ['params_file', 'state_params_file']]),
                receiver_action(
            context, [args["state_params_file"], args["params_file"]], args,
            condition=IfCondition(args["start_state_receive"]))]

    actions += [
        OpaqueFunction(function=mocap_node),
        node("pure_pursuit_controller", extra={"path_file": args["path_file"]},
             condition=IfCondition(args["start_tracking"])),
        node("safety_supervisor", "tracking_safety_supervisor",
             condition=IfCondition(args["start_tracking"])),
        node("trajectory_recorder", extra={"output_file": args["recording_file"]},
             condition=IfCondition(args["start_recorder"])),
    ]
    for mode, executable in (("speed", "longitudinal_controller"),
                             ("throttle", "fixed_throttle_controller")):
        extra = None if mode == "speed" else {
            "fixed_throttle": ParameterValue(args["fixed_throttle"],
                                              value_type=float),
            "max_throttle": ParameterValue(args["fixed_throttle_limit"],
                                           value_type=float),
        }
        condition = IfCondition(PythonExpression([
            "'", args["start_longitudinal"], "'.lower() == 'true' and '",
            args["longitudinal_mode"], "' == '", mode, "'",
        ]))
        actions.append(node(executable, extra=extra, condition=condition))
    actions.append(node("stm32_serial_bridge", extra={
        "dry_run": ParameterValue(args["serial_dry_run"], value_type=bool),
    }, condition=IfCondition(args["start_serial_bridge"])))
    actions.append(Node(
        package="rviz2", executable="rviz2", name="tracking_light_rviz",
        arguments=["-d", args["rviz_config"]], output="screen",
        condition=IfCondition(args["start_rviz"]),
    ))
    return LaunchDescription(actions)
