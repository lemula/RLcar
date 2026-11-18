"""Validate Pure Pursuit delay wiring before launching vehicle nodes."""

import math

from .launch_support import read_yaml


def pure_pursuit_overrides(delay, profile_path, state_path):
    profile = read_yaml(profile_path)
    source = read_yaml(state_path).get('mocap_pose_adapter', {}).get('ros__parameters', {})
    pp = profile.get('pure_pursuit_controller', {}).get('ros__parameters', {})
    safety = profile.get('tracking_safety_supervisor', {}).get('ros__parameters', {})
    throttle = profile.get('fixed_throttle_controller', {}).get('ros__parameters', {})
    serial = profile.get('stm32_serial_bridge', {}).get('ros__parameters', {})
    if not all((source, pp, safety, throttle, serial)):
        raise ValueError('receiver and Pure Pursuit profiles must define all five nodes')
    if not source.get('local_frame_enabled') or not pp.get('use_local_coordinates'):
        raise ValueError('delayed lane change requires local coordinates')
    pairs = (
        (pp.get('odom_topic'), source.get('local_odom_topic')),
        (pp.get('localization_valid_topic'), source.get('local_valid_topic')),
        (pp.get('local_origin_topic'), source.get('local_origin_topic')),
        (pp.get('local_frame_id'), source.get('local_frame_id')),
        (safety.get('odom_topic'), source.get('output_odom_topic')),
        (safety.get('localization_valid_topic'), source.get('state_valid_topic')),
        (safety.get('expected_frame_id'), source.get('output_frame_id')),
        (pp.get('raw_steering_topic'), safety.get('raw_steering_topic')),
        (pp.get('raw_speed_topic'), safety.get('raw_speed_topic')),
        (throttle.get('target_speed_topic'), safety.get('output_speed_topic')),
        (serial.get('steering_topic'), safety.get('output_steering_topic')),
        (serial.get('throttle_topic'), throttle.get('throttle_topic')),
        (delay['state_input_topic'], source.get('local_odom_topic')),
        (delay['state_valid_input_topic'], source.get('local_valid_topic')),
        (delay['steering_input_topic'], safety.get('output_steering_topic')),
        (delay['throttle_input_topic'], throttle.get('throttle_topic')),
        (delay['controller_valid_topic'], '/tracking/controller_valid'),
        (delay['safety_enabled_topic'], '/tracking/safety_enabled'),
        (delay['emergency_stop_topic'], safety.get('emergency_stop_topic')),
        (delay['goal_reached_topic'], '/tracking/goal_reached'),
    )
    if any(left is None or right is None or left != right for left, right in pairs):
        raise ValueError('source, raw safety and delay profile wiring mismatch')
    if not all(safety.get(key) for key in (
            'require_emergency_topic', 'require_steering_feedback',
            'require_stm32_connection', 'required_firmware_id')):
        raise ValueError('emergency, steering feedback, STM32 and firmware gates required')
    if not all((pp.get('require_localization_valid'), pp.get('require_safety_enabled'),
                safety.get('require_localization_valid'))):
        raise ValueError('controller and safety localization heartbeats required')
    original = {source['local_odom_topic'], source['local_valid_topic'],
                safety['output_steering_topic'], throttle['throttle_topic']}
    outputs = {delay[key] for key in (
        'state_output_topic', 'state_valid_output_topic',
        'steering_output_topic', 'throttle_output_topic')}
    if len(outputs) != 4 or original & outputs:
        raise ValueError('delay output topics must be distinct from live inputs')
    period = float(delay['sample_period'])
    age = float(delay['input_timeout']) + int(delay['state_upper_steps']) * period + 2 * period
    if not math.isfinite(age) or age <= 0:
        raise ValueError('invalid delayed state age budget')
    serial_limit = math.radians(float(serial['max_steering_deg']))
    controller_limit = float(pp['max_steering_angle'])
    safety_limit = float(safety['max_steering_angle'])
    steering_limit = min(serial_limit, controller_limit, safety_limit)
    if not math.isfinite(steering_limit) or steering_limit <= 0:
        raise ValueError('invalid steering limit')
    if float(delay['max_abs_steering_rad']) < safety_limit:
        raise ValueError('delay steering input bound below safety output bound')
    return {
        'controller': {
            'odom_topic': delay['state_output_topic'],
            'localization_valid_topic': delay['state_valid_output_topic'],
            'max_pose_age': age,
            'control_rate': 1.0 / period,
            'max_steering_angle': steering_limit,
        },
        'serial': {
            'steering_topic': delay['steering_output_topic'],
            'throttle_topic': delay['throttle_output_topic'],
            'command_timeout': float(delay['execution_timeout']),
        },
    }
