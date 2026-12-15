import pytest
import yaml

from vehicle_delay.launch_support import delay_parameters,pid_overrides
from vehicle_delay.settings import DEFAULTS


def dump(path,data):
    path.write_text(yaml.safe_dump(data))
    return str(path)


@pytest.fixture
def pursuit_path(tmp_path):
    return dump(tmp_path/'pursuit.yaml',{
        'pure_pursuit_controller':{'ros__parameters':{
            'pose_timeout':2.5,'localization_valid_timeout':2.5,
            'max_start_distance':0.3,'max_start_heading_error':0.2617993877991494}},
        'tracking_safety_supervisor':{'ros__parameters':{
            'pose_timeout':2.5,'localization_valid_timeout':2.5}},
    })


@pytest.mark.parametrize('delay_throttle, throttle_topic', [
    (False, '/truck/cmd_throttle'),
    (True, '/delay/actuation/throttle'),
])
def test_wrapper_aligns_delayed_pid_timing_and_start_gate(
        tmp_path, pursuit_path, delay_throttle, throttle_topic):
    pid=dump(tmp_path/'pid.yaml',{'pid_tracking_controller':{'ros__parameters':{
        'control_rate':20.0,'pose_timeout':0.25}}})
    state=dump(tmp_path/'state.yaml',{})
    actuation=dump(tmp_path/'actuation.yaml',{})
    delay={**DEFAULTS,'state_lower_steps':8,'state_upper_steps':9,
           'delay_throttle':delay_throttle}
    result=pid_overrides(delay,pid,state,actuation,pursuit_path)
    assert float(result['max_pose_age']) == pytest.approx(0.8)
    assert result['allow_state_hold'] == 'false'
    assert result['check_cached_pose_age'] == 'false'
    assert result['require_safety_enabled'] == 'true'
    assert result['safety_require_emergency_topic'] == 'false'
    assert float(result['max_start_distance']) == pytest.approx(0.3)
    assert float(result['max_start_heading_error']) == pytest.approx(0.2617993877991494)
    for name in ('pose_timeout','localization_valid_timeout'):
        assert float(result[name]) == pytest.approx(2.5)
        assert float(result[f'safety_{name}']) == pytest.approx(2.5)
    assert result['odom_topic'] == '/delay/vehicle/odometry'
    assert result['serial_steering_topic'] == '/delay/actuation/steering_angle'
    assert result['serial_throttle_topic'] == throttle_topic
    assert 'fixed_throttle' not in result


def test_bad_topic_wiring_and_mismatched_period_are_rejected(tmp_path,pursuit_path):
    empty=dump(tmp_path/'empty.yaml',{})
    with pytest.raises(ValueError,match='wiring'):
        pid_overrides({**DEFAULTS,'state_input_topic':'/wrong'},empty,empty,empty,pursuit_path)
    with pytest.raises(ValueError,match='control_rate'):
        pid_overrides({**DEFAULTS,'sample_period':0.1},empty,empty,empty,pursuit_path)


def test_raw_safety_state_cannot_be_silently_replaced(tmp_path,pursuit_path):
    empty=dump(tmp_path/'empty.yaml',{})
    bad=dump(tmp_path/'bad.yaml',{'tracking_safety_supervisor':{'ros__parameters':{
        'odom_topic':'/delay/vehicle/odometry'}}})
    with pytest.raises(ValueError,match='undelayed'):
        pid_overrides(DEFAULTS,empty,empty,bad,pursuit_path)


def test_profile_rejects_unknown_bounds_instead_of_silently_ignoring(tmp_path):
    bad=dump(tmp_path/'bad.yaml',{'vehicle_delay':{'ros__parameters':{'state_upper_step':8}}})
    with pytest.raises(ValueError):
        delay_parameters(bad)



def test_local_delay_keeps_safety_on_world_while_controller_uses_local(tmp_path,pursuit_path):
    pid=dump(tmp_path/'pid.yaml',{'pid_tracking_controller':{'ros__parameters':{
        'use_local_coordinates':True}}})
    state=dump(tmp_path/'state.yaml',{'mocap_pose_adapter':{'ros__parameters':{
        'local_frame_enabled':True}}})
    empty=dump(tmp_path/'empty.yaml',{})
    delay={**DEFAULTS,'state_input_topic':'/vehicle/local_odometry',
           'state_valid_input_topic':'/vehicle/localization_valid_local'}
    result=pid_overrides(delay,pid,state,empty,pursuit_path)
    assert result['odom_topic']=='/delay/vehicle/odometry'
    bad=dump(tmp_path/'bad.yaml',{'tracking_safety_supervisor':{'ros__parameters':{
        'odom_topic':'/vehicle/local_odometry'}}})
    with pytest.raises(ValueError,match='undelayed'):
        pid_overrides(delay,pid,state,bad,pursuit_path)
    with pytest.raises(ValueError,match='local_frame_enabled'):
        pid_overrides(delay,pid,empty,empty,pursuit_path)
