import math

import pytest
import yaml

from vehicle_delay.pure_pursuit_launch_support import pure_pursuit_overrides
from vehicle_delay.settings import DEFAULTS


def profiles(tmp_path):
    profile = {
        'pure_pursuit_controller': {'ros__parameters': {
            'use_local_coordinates': True, 'odom_topic': '/vehicle/local_odometry',
            'localization_valid_topic': '/vehicle/localization_valid_local',
            'local_origin_topic': '/vehicle/local_origin', 'local_frame_id': 'tracking_local',
            'raw_steering_topic': '/tracking/raw_steering_angle',
            'raw_speed_topic': '/tracking/raw_speed',
            'require_localization_valid': True, 'require_safety_enabled': True,
            'max_steering_angle': 0.52,
        }},
        'tracking_safety_supervisor': {'ros__parameters': {
            'odom_topic': '/vehicle/odometry',
            'localization_valid_topic': '/vehicle/localization_valid',
            'expected_frame_id': 'mocap_world',
            'raw_steering_topic': '/tracking/raw_steering_angle',
            'raw_speed_topic': '/tracking/raw_speed',
            'output_steering_topic': '/truck/cmd_steering_angle',
            'output_speed_topic': '/truck/cmd_speed',
            'emergency_stop_topic': '/truck/emergency_stop',
            'require_emergency_topic': True, 'require_steering_feedback': True,
            'require_stm32_connection': True,
            'required_firmware_id': 'cmd-zgt6-tft-adc-4',
            'require_localization_valid': True,
            'max_steering_angle': 0.52,
        }},
        'fixed_throttle_controller': {'ros__parameters': {
            'target_speed_topic': '/truck/cmd_speed',
            'throttle_topic': '/truck/cmd_throttle',
        }},
        'stm32_serial_bridge': {'ros__parameters': {
            'steering_topic': '/truck/cmd_steering_angle',
            'throttle_topic': '/truck/cmd_throttle',
            'max_steering_deg': 20.0,
        }},
    }
    source = {'mocap_pose_adapter': {'ros__parameters': {
        'local_frame_enabled': True, 'local_odom_topic': '/vehicle/local_odometry',
        'local_valid_topic': '/vehicle/localization_valid_local',
        'local_origin_topic': '/vehicle/local_origin', 'local_frame_id': 'tracking_local',
        'output_odom_topic': '/vehicle/odometry',
        'state_valid_topic': '/vehicle/localization_valid',
        'output_frame_id': 'mocap_world',
    }}}
    return profile, source


def write(tmp_path, profile, source):
    p = tmp_path / 'tracking.yaml'
    s = tmp_path / 'state.yaml'
    p.write_text(yaml.safe_dump(profile), encoding='utf-8')
    s.write_text(yaml.safe_dump(source), encoding='utf-8')
    return str(p), str(s)


def delay_profile():
    return {**DEFAULTS,
            'state_lower_steps': 4, 'state_upper_steps': 8,
            'control_lower_steps': 4, 'control_upper_steps': 8,
            'state_input_topic': '/vehicle/local_odometry',
            'state_valid_input_topic': '/vehicle/localization_valid_local'}


def test_delay_profile_routes_raw_safety_and_caps_steering(tmp_path):
    p, s = write(tmp_path, *profiles(tmp_path))
    result = pure_pursuit_overrides(delay_profile(), p, s)
    assert result['controller']['odom_topic'] == '/delay/vehicle/odometry'
    assert result['controller']['localization_valid_topic'] == '/delay/vehicle/localization_valid'
    assert result['controller']['max_pose_age'] == pytest.approx(0.75)
    assert result['controller']['control_rate'] == pytest.approx(20.0)
    assert result['controller']['max_steering_angle'] == pytest.approx(math.radians(20))
    assert result['serial']['steering_topic'] == '/delay/actuation/steering_angle'
    assert result['serial']['throttle_topic'] == '/delay/actuation/throttle'
    assert result['serial']['command_timeout'] == 0.25


def test_raw_safety_source_and_required_gates_cannot_be_bypassed(tmp_path):
    profile, source = profiles(tmp_path)
    profile['tracking_safety_supervisor']['ros__parameters']['odom_topic'] = '/delay/vehicle/odometry'
    p, s = write(tmp_path, profile, source)
    with pytest.raises(ValueError, match='wiring'):
        pure_pursuit_overrides(delay_profile(), p, s)
    profile, source = profiles(tmp_path)
    profile['tracking_safety_supervisor']['ros__parameters']['require_steering_feedback'] = False
    p, s = write(tmp_path, profile, source)
    with pytest.raises(ValueError, match='gates'):
        pure_pursuit_overrides(delay_profile(), p, s)


def test_delay_input_output_loop_is_rejected(tmp_path):
    p, s = write(tmp_path, *profiles(tmp_path))
    delay = delay_profile()
    delay['state_output_topic'] = '/vehicle/local_odometry'
    with pytest.raises(ValueError, match='distinct'):
        pure_pursuit_overrides(delay, p, s)
