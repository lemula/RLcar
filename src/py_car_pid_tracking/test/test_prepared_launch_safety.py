"""Keep the PID execution chain aligned with the known PP hardware gates."""
import copy
import math
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
import pytest
import yaml

from py_car_pid_tracking.launch_safety import safety_overrides


def profiles():
    document = yaml.safe_load((Path(__file__).parents[1]/'config/pid_tracking.yaml').read_text())
    source = yaml.safe_load((Path(get_package_share_directory('state_receive'))/
                             'config/state_receive.yaml').read_text())['mocap_pose_adapter']['ros__parameters']
    return document, document['pid_tracking_controller']['ros__parameters'], source


def test_profile_layers_have_matching_command_limits_and_keep_hardware_gates():
    document, pid, _ = profiles()
    safety = document['tracking_safety_supervisor']['ros__parameters']
    serial = document['stm32_serial_bridge']['ros__parameters']
    assert safety['max_steering_angle'] == pytest.approx(math.radians(pid['steer_limit_deg']))
    assert serial['max_steering_deg'] == pid['steer_limit_deg']
    assert safety['require_emergency_topic'] is False
    for key in ['require_steering_feedback', 'require_stm32_connection', 'require_localization_valid']:
        assert safety[key]
    assert safety['required_firmware_id'] == 'cmd-zgt6-tft-adc-4'
    assert safety['max_measured_speed'] > 0
    assert not safety['start_enabled'] and not pid['output_enabled'] and serial['dry_run']
    assert Path(pid['path_file']).is_file()


def test_lane_change_localization_timeouts_match_pure_pursuit():
    document, pid, _ = profiles()
    path = Path(get_package_share_directory('truck_path_tracking'))
    with (path / 'config' / 'pure_pursuit_lane_change.yaml').open() as stream:
        pursuit = yaml.safe_load(stream)
    safety = document['tracking_safety_supervisor']['ros__parameters']
    pursuit_controller = pursuit['pure_pursuit_controller']['ros__parameters']
    pursuit_safety = pursuit['tracking_safety_supervisor']['ros__parameters']
    for name in ('pose_timeout', 'localization_valid_timeout'):
        assert pid[name] == pursuit_controller[name]
        assert safety[name] == pursuit_safety[name]
    assert safety['command_timeout'] == pursuit_safety['command_timeout']


def test_default_launch_preserves_profile_emergency_setting():
    document, pid, source = profiles()
    safety = document['tracking_safety_supervisor']['ros__parameters']
    assert safety_overrides('false', 'false', pid, source, safety) == {'start_enabled': False}


def test_operator_mode_requires_ack_and_keeps_feedback_and_localization_gates():
    document, pid, source = profiles()
    safety = document['tracking_safety_supervisor']['ros__parameters']
    with pytest.raises(ValueError, match='manual_hardware_estop_ack'):
        safety_overrides('true', 'false', pid, source, safety)
    assert safety_overrides('true', 'true', pid, source, safety) == {
        'start_enabled': False, 'require_emergency_topic': False}
    for key in ['require_steering_feedback', 'require_stm32_connection', 'require_localization_valid']:
        bad = copy.deepcopy(safety)
        bad[key] = False
        with pytest.raises(ValueError, match=key):
            safety_overrides('true', 'true', pid, source, bad)
    bad = copy.deepcopy(safety)
    bad['localization_valid_topic'] = '/delay/invalid'
    with pytest.raises(ValueError, match='wiring'):
        safety_overrides('true', 'true', pid, source, bad)


def test_invalid_mode_arguments_and_world_test_mode_rejected():
    document, pid, source = profiles()
    safety = document['tracking_safety_supervisor']['ros__parameters']
    with pytest.raises(ValueError, match='true or false'):
        safety_overrides('yes', 'true', pid, source, safety)
    pid = {**pid, 'use_local_coordinates': False}
    with pytest.raises(ValueError, match='local coordinates'):
        safety_overrides('true', 'true', pid, source, safety)
