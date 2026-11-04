import pytest
import yaml

from vehicle_delay.launch_support import delay_parameters,pid_overrides
from vehicle_delay.settings import DEFAULTS


def dump(path,data):
    path.write_text(yaml.safe_dump(data))
    return str(path)


def test_wrapper_adds_only_age_budget_and_io_hooks(tmp_path):
    pid=dump(tmp_path/'pid.yaml',{'pid_tracking_controller':{'ros__parameters':{
        'control_rate':20.0,'pose_timeout':0.25}}})
    state=dump(tmp_path/'state.yaml',{})
    actuation=dump(tmp_path/'actuation.yaml',{})
    delay={**DEFAULTS,'state_lower_steps':4,'state_upper_steps':8}
    result=pid_overrides(delay,pid,state,actuation)
    assert float(result['max_pose_age']) == pytest.approx(0.65)
    assert result['allow_state_hold'] == 'true'
    assert result['odom_topic'] == '/delay/vehicle/odometry'
    assert 'pose_timeout' not in result
    assert 'fixed_throttle' not in result


def test_bad_topic_wiring_and_mismatched_period_are_rejected(tmp_path):
    empty=dump(tmp_path/'empty.yaml',{})
    with pytest.raises(ValueError,match='wiring'):
        pid_overrides({**DEFAULTS,'state_input_topic':'/wrong'},empty,empty,empty)
    with pytest.raises(ValueError,match='control_rate'):
        pid_overrides({**DEFAULTS,'sample_period':0.1},empty,empty,empty)


def test_raw_safety_state_cannot_be_silently_replaced(tmp_path):
    empty=dump(tmp_path/'empty.yaml',{})
    bad=dump(tmp_path/'bad.yaml',{'tracking_safety_supervisor':{'ros__parameters':{
        'odom_topic':'/delay/vehicle/odometry'}}})
    with pytest.raises(ValueError,match='undelayed'):
        pid_overrides(DEFAULTS,empty,empty,bad)


def test_profile_rejects_unknown_bounds_instead_of_silently_ignoring(tmp_path):
    bad=dump(tmp_path/'bad.yaml',{'vehicle_delay':{'ros__parameters':{'state_upper_step':8}}})
    with pytest.raises(ValueError):
        delay_parameters(bad)



def test_local_delay_keeps_safety_on_world_while_controller_uses_local(tmp_path):
    pid=dump(tmp_path/'pid.yaml',{'pid_tracking_controller':{'ros__parameters':{
        'use_local_coordinates':True}}})
    state=dump(tmp_path/'state.yaml',{'mocap_pose_adapter':{'ros__parameters':{
        'local_frame_enabled':True}}})
    empty=dump(tmp_path/'empty.yaml',{})
    delay={**DEFAULTS,'state_input_topic':'/vehicle/local_odometry',
           'state_valid_input_topic':'/vehicle/localization_valid_local'}
    result=pid_overrides(delay,pid,state,empty)
    assert result['odom_topic']=='/delay/vehicle/odometry'
    bad=dump(tmp_path/'bad.yaml',{'tracking_safety_supervisor':{'ros__parameters':{
        'odom_topic':'/vehicle/local_odometry'}}})
    with pytest.raises(ValueError,match='undelayed'):
        pid_overrides(delay,pid,state,bad)
    with pytest.raises(ValueError,match='local_frame_enabled'):
        pid_overrides(delay,pid,empty,empty)
