"""Launch constrained LTV-MPC controller on the RLcar stack (disarmed by default)."""
from pathlib import Path
import subprocess

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from mpc.control import validate_bounds
from mpc.route import resolve_route_path
from state_receive.launch_support import receiver_action
from tracking_experiment.launch_support import recorder_action, recording_defaults
from vehicle_delay.delay_arguments import parse_near_zero_delay, resolved_delay_file
from vehicle_delay.launch_support import delay_parameters, pid_overrides, read_yaml


def _pkg_config(package: str, filename: str) -> str:
    return str(Path(get_package_share_directory(package)) / 'config' / filename)


def _flag(value: str) -> bool:
    low = value.strip().lower()
    if low not in ('true', 'false'):
        raise ValueError(f'boolean argument must be true or false, got {value!r}')
    return low == 'true'


def _check_serial_port() -> None:
    result = subprocess.run(['fuser', '/dev/ttyTHS1'], capture_output=True, text=True)
    if (
        not Path('/dev/ttyTHS1').is_char_device()
        or result.returncode != 1
        or result.stdout.strip()
        or result.stderr.strip()
    ):
        raise RuntimeError('/dev/ttyTHS1 busy, missing, or ownership unknown')


def defaults() -> dict:
    return dict(
        recording_defaults(),
        params_file=_pkg_config('mpc', 'mpc.yaml'),
        path_file='4s.yaml',
        near_zero_delay='0,0,0,0',
        horizon='25',
        wheelbase='0.51',
        actuator_tau_s='0.20',
        max_steering_rate_radps='0.40',
        q_ey='45.0',
        q_epsi='12.0',
        r_ddelta='25.0',
        delay_compensation_mode='none',
        output_enabled='false',
        start_serial_bridge='false',
        serial_dry_run='true',
        manual_hardware_estop_ack='false',
        fixed_throttle='0.0',
        start_state_receive='false',
        mocap_ip='__from_config__',
        rigid_body_id='__from_config__',
        rigid_body_name='__from_config__',
    )


def configure(context):
    args = {k: LaunchConfiguration(k) for k in defaults()}
    p = {k: v.perform(context) for k, v in args.items()}

    route_path = resolve_route_path(p['path_file'])
    bounds = validate_bounds(parse_near_zero_delay(p['near_zero_delay']))

    throttle = float(p['fixed_throttle'])
    active = _flag(p['output_enabled'])
    ack = _flag(p['manual_hardware_estop_ack'])
    serial = _flag(p['start_serial_bridge'])
    dry = _flag(p['serial_dry_run'])
    receive = _flag(p['start_state_receive'])

    if not 0.0 <= throttle <= 0.20:
        raise ValueError('fixed_throttle must be in [0.0, 0.20]')
    if active and not (serial and not dry and ack and throttle > 0.0):
        raise ValueError(
            'hardware mode requires start_serial_bridge:=true, serial_dry_run:=false, '
            'manual_hardware_estop_ack:=true, and fixed_throttle > 0'
        )
    if not active and (serial or not dry):
        raise ValueError('disabled mpc launch never starts an active serial bridge')

    truck = _pkg_config('truck_path_tracking', 'tracking.yaml')
    pid = _pkg_config('py_car_pid_tracking', 'pid_tracking.yaml')
    state = _pkg_config('state_receive', 'state_receive.yaml')
    delay = _pkg_config('vehicle_delay', 'delay.yaml')
    pursuit = _pkg_config('truck_path_tracking', 'pure_pursuit_lane_change.yaml')

    snapshot = resolved_delay_file(delay, p['near_zero_delay'], '0')
    params = delay_parameters(snapshot)
    pid_overrides(params, pid, state, truck, pursuit)
    profile = read_yaml(pid)
    safety = profile['tracking_safety_supervisor']['ros__parameters']
    bridge = profile['stm32_serial_bridge']['ros__parameters']
    ctrl = profile['pid_tracking_controller']['ros__parameters']

    if (
        not all(
            safety[k]
            for k in ('require_localization_valid', 'require_steering_feedback', 'require_stm32_connection')
        )
        or safety['required_firmware_id'] != 'cmd-zgt6-tft-adc-4'
        or bridge['port'] != '/dev/ttyTHS1'
        or bridge['steering_feedback_sign'] != -1.0
        or ctrl['steering_sign'] != -1.0
        or not ctrl['use_local_coordinates']
        or params['sample_period'] != 0.05
        or params['delay_throttle']
        or params['execution_timeout'] != 0.25
        or params['state_update_steps'] != 1
        or params['state_seed_scale'] != 1000
    ):
        raise ValueError('incompatible hardware, steering, or delay profile')

    if active:
        _check_serial_port()

    relay = active and bounds[3] > 0
    steering_topic = params['steering_output_topic'] if relay else '/truck/cmd_steering_angle'
    args['record_extra_config_file'] = snapshot

    actions = [
        recorder_action(
            args,
            odom_topic='/vehicle/local_odometry',
            valid_topic='/vehicle/localization_valid_local',
            controller_topic='/mpc/status',
            control_odom_topic='/mpc/control_odometry',
            mode='eth',
            config_files=[p['params_file'], truck, pid, state, str(route_path)],
            execution_steering_topic=steering_topic,
            execution_throttle_topic='/truck/cmd_throttle',
        )
    ]

    if receive:
        actions.append(receiver_action(context, [state], args))

    def process(pkg, exe, name, parameters, **kwargs):
        return Node(
            package=pkg,
            executable=exe,
            name=name,
            output='screen',
            parameters=parameters,
            on_exit=Shutdown(reason=name + ' exited'),
            **kwargs,
        )

    controller_overrides = {
        'path_file': str(route_path),
        'horizon': int(p['horizon']),
        'wheelbase': float(p['wheelbase']),
        'actuator_tau_s': float(p['actuator_tau_s']),
        'max_steering_rate_radps': float(p['max_steering_rate_radps']),
        'q_ey': float(p['q_ey']),
        'q_epsi': float(p['q_epsi']),
        'r_ddelta': float(p['r_ddelta']),
        'delay_compensation_mode': p['delay_compensation_mode'],
        'output_enabled': active,
        'fixed_throttle': throttle,
        'delay_bounds': list(bounds),
        'manual_hardware_estop_ack': ack,
    }
    actions.append(
        process(
            'mpc',
            'tracker',
            'mpc_tracking_controller',
            [p['params_file'], controller_overrides],
        )
    )

    if not active:
        return actions

    if relay:
        control_only = dict(
            params,
            state_lower_steps=0,
            state_upper_steps=0,
            state_valid_output_topic='/mpc/relay_valid',
            state_output_topic='/mpc/relay_odom',
            speed_output_topic='/mpc/relay_speed',
        )
        actions.append(process('vehicle_delay', 'delay_bridge', 'vehicle_delay', [control_only]))

    actions.extend(
        [
            process(
                'truck_path_tracking',
                'safety_supervisor',
                'tracking_safety_supervisor',
                [
                    truck,
                    pid,
                    dict(
                        start_enabled=False,
                        command_timeout=0.25,
                        pose_timeout=0.25,
                        localization_valid_timeout=0.25,
                        max_steering_angle=0.3490658503988659,
                        max_measured_speed=1.0,
                        max_steering_rate=float(p['max_steering_rate_radps']),
                        feedback_timeout=0.35,
                    ),
                ],
            ),
            process(
                'truck_path_tracking',
                'fixed_throttle_controller',
                'fixed_throttle_controller',
                [truck, pid, dict(fixed_throttle=throttle, max_throttle=0.20, target_timeout=0.25)],
            ),
            process(
                'truck_path_tracking',
                'stm32_serial_bridge',
                'stm32_serial_bridge',
                [
                    truck,
                    pid,
                    dict(
                        steering_topic=steering_topic,
                        throttle_topic='/truck/cmd_throttle',
                        max_steering_deg=20.0,
                        command_timeout=0.25,
                        dry_run=False,
                    ),
                ],
                prefix='flock -n -F /tmp/rlcar_mpc_ttyTHS1.lock',
            ),
        ]
    )
    return actions


def generate_launch_description():
    return LaunchDescription(
        [
            *[DeclareLaunchArgument(k, default_value=v) for k, v in defaults().items()],
            OpaqueFunction(function=configure),
        ]
    )
