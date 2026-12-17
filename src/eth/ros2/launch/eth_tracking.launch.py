"""Launch ETH on the existing RLcar stack, disarmed by default."""
from pathlib import Path
import subprocess

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from eth_shadow.adapter import TEST_PATHS, ROUTES
from eth_shadow.control import validate_bounds
from eth_shadow.recurrent1214 import DEFAULT_MODEL_DIR, SUPPORTED_ROUTES
from state_receive.launch_support import receiver_action
from tracking_experiment.launch_support import recorder_action, recording_defaults
from vehicle_delay.delay_arguments import parse_near_zero_delay, resolved_delay_file
from vehicle_delay.launch_support import delay_parameters, read_yaml, pid_overrides


def config(package, file):
    return str(Path(get_package_share_directory(package)) / 'config' / file)


def flag(value):
    if value.lower() not in ('true', 'false'):
        raise ValueError('boolean arguments must be true or false')
    return value.lower() == 'true'


def check_port():
    # Check before creating any launch actions. flock also serializes ETH launches.
    result = subprocess.run(['fuser', '/dev/ttyTHS1'], capture_output=True, text=True)
    if (not Path('/dev/ttyTHS1').is_char_device() or result.returncode != 1
            or result.stdout.strip() or result.stderr.strip()):
        raise RuntimeError('/dev/ttyTHS1 busy, missing or ownership unknown')


def defaults():
    return dict(recording_defaults(), path_file='4s.yaml', near_zero_delay='0,0,0,0',
                output_enabled='false', start_serial_bridge='false', serial_dry_run='true',
                manual_hardware_estop_ack='false', fixed_throttle='0.0',
                model_dir=DEFAULT_MODEL_DIR, model_speed_mps='0.60',
                start_state_receive='false', mocap_ip='__from_config__',
                rigid_body_id='__from_config__', rigid_body_name='__from_config__')


def configure(context):
    args = {k: LaunchConfiguration(k) for k in defaults()}
    p = {k: v.perform(context) for k, v in args.items()}
    if p['path_file'] not in ROUTES:
        raise ValueError('path_file must be one of ' + ', '.join(ROUTES))
    bounds = validate_bounds(parse_near_zero_delay(p['near_zero_delay']))
    model_speed = float(p['model_speed_mps'])
    if p['model_dir'] == 'pp4':
        p['model_dir'] = ''
    if p['model_dir'] and p['path_file'] not in SUPPORTED_ROUTES:
        raise ValueError('eth_1214 supports ' + ', '.join(SUPPORTED_ROUTES))
    if p['model_dir'] and not .45 <= model_speed <= .75:
        raise ValueError('eth_1214 nominal speed must be within 0.45..0.75 m/s')
    throttle = float(p['fixed_throttle'])
    active = flag(p['output_enabled'])
    ack = flag(p['manual_hardware_estop_ack'])
    serial = flag(p['start_serial_bridge'])
    dry = flag(p['serial_dry_run'])
    receive = flag(p['start_state_receive'])
    if not 0 <= throttle <= .20:
        raise ValueError('fixed_throttle must be in [0,0.20]')
    if active and not (serial and not dry and ack and throttle > 0):
        raise ValueError('hardware mode requires serial bridge, dry_run=false, hardware estop ack and throttle')
    if not active and (serial or not dry):
        raise ValueError('disabled ETH launch never starts a serial bridge')

    truck = config('truck_path_tracking', 'tracking.yaml')
    pid = config('py_car_pid_tracking', 'pid_tracking.yaml')
    state = config('state_receive', 'state_receive.yaml')
    delay = config('vehicle_delay', 'delay.yaml')
    pursuit = config('truck_path_tracking', 'pure_pursuit_lane_change.yaml')
    snapshot = resolved_delay_file(delay, p['near_zero_delay'], '0')
    params = delay_parameters(snapshot)
    pid_overrides(params, pid, state, truck, pursuit)
    profile = read_yaml(pid)
    safety = profile['tracking_safety_supervisor']['ros__parameters']
    bridge = profile['stm32_serial_bridge']['ros__parameters']
    ctrl = profile['pid_tracking_controller']['ros__parameters']
    if (not all(safety[k] for k in ('require_localization_valid', 'require_steering_feedback',
                                    'require_stm32_connection'))
            or safety['required_firmware_id'] != 'cmd-zgt6-tft-adc-4'
            or bridge['port'] != '/dev/ttyTHS1' or bridge['steering_feedback_sign'] != -1.
            or ctrl['steering_sign'] != -1. or not ctrl['use_local_coordinates']
            or params['sample_period'] != .05 or params['delay_throttle']
            or params['execution_timeout'] != .25 or params['state_update_steps'] != 1
            or params['state_seed_scale'] != 1000):
        raise ValueError('incompatible hardware, steering or delay profile')
    if active:
        check_port()
    # Only steering goes through the command relay. The controller delays a
    # complete physical observation itself, including ADC, rates and preview.
    relay = active and bounds[3] > 0
    steering = params['steering_output_topic'] if relay else '/truck/cmd_steering_angle'
    args['record_extra_config_file'] = snapshot
    actions = [recorder_action(
        args, odom_topic='/vehicle/local_odometry', valid_topic='/vehicle/localization_valid_local',
        controller_topic='/eth/tracking/status', control_odom_topic='/eth/control_odometry',
        mode='eth', config_files=[truck, pid, state, str(TEST_PATHS/p['path_file'])],
        execution_steering_topic=steering, execution_throttle_topic='/truck/cmd_throttle')]
    if receive:
        actions.append(receiver_action(context, [state], args))

    def process(pkg, exe, name, parameters, **kwargs):
        return Node(package=pkg, executable=exe, name=name, output='screen',
                    parameters=parameters, on_exit=Shutdown(reason=name+' exited'), **kwargs)

    actions.append(process('eth_shadow', 'tracker', 'eth_tracking_controller', [{
        'path_file': p['path_file'], 'output_enabled': active, 'fixed_throttle': throttle,
        'delay_bounds': list(bounds), 'manual_hardware_estop_ack': ack,
        'model_dir': p['model_dir'], 'model_speed_mps': model_speed}]))
    if not active:
        return actions
    if relay:
        control_only = dict(params, state_lower_steps=0, state_upper_steps=0,
                            state_valid_output_topic='/eth/relay_valid',
                            state_output_topic='/eth/relay_odom', speed_output_topic='/eth/relay_speed')
        actions.append(process('vehicle_delay', 'delay_bridge', 'vehicle_delay', [control_only]))
    actions.extend([
        process('truck_path_tracking', 'safety_supervisor', 'tracking_safety_supervisor',
                [truck, pid, dict(start_enabled=False, command_timeout=.25, pose_timeout=.25,
                                  localization_valid_timeout=.25, max_steering_angle=0.3490658503988659,
                                  max_measured_speed=.75 if p['model_dir'] else 1.,
                                  feedback_timeout=.35)]),
        process('truck_path_tracking', 'fixed_throttle_controller', 'fixed_throttle_controller',
                [truck, pid, dict(fixed_throttle=throttle, max_throttle=.20, target_timeout=.25)]),
        process('truck_path_tracking', 'stm32_serial_bridge', 'stm32_serial_bridge',
                [truck, pid, dict(steering_topic=steering, throttle_topic='/truck/cmd_throttle',
                                  max_steering_deg=20., command_timeout=.25, dry_run=False)],
                prefix='flock -n -F /tmp/rlcar_eth_ttyTHS1.lock'),
    ])
    return actions


def generate_launch_description():
    return LaunchDescription([
        *[DeclareLaunchArgument(k, default_value=v) for k, v in defaults().items()],
        OpaqueFunction(function=configure),
    ])
