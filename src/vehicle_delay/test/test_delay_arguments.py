from pathlib import Path

import pytest
import yaml

from vehicle_delay.delay_arguments import parse_near_zero_delay, resolved_delay_file
from vehicle_delay.launch_support import delay_parameters


@pytest.mark.parametrize('text,expected', [
    ('8,9,8,9', (8,9,8,9)), (' 1,2,3,4 ', (1,2,3,4)),
    ('0,0,0,0', (0,0,0,0)), ('8,8,9,9', (8,8,9,9))])
def test_delay_tuple_order(text, expected):
    assert parse_near_zero_delay(text) == expected


@pytest.mark.parametrize('text', ['8,9,8', '8,9,8,9,0', '8,,8,9',
                                 '1.0,2,1,2', '-1,2,1,2', '9,8,8,9',
                                 '8,9,9,8', '0,2001,0,1', 'true,1,0,1'])
def test_bad_tuple_is_rejected(text):
    with pytest.raises(ValueError):
        parse_near_zero_delay(text)


def test_effective_snapshot_overrides_bounds_only_and_preserves_original(tmp_path):
    original = tmp_path/'original.yaml'
    original.write_text(yaml.safe_dump({'vehicle_delay': {'ros__parameters': {
        'sample_period': .05, 'state_lower_steps': 1, 'state_upper_steps': 2,
        'control_lower_steps': 3, 'control_upper_steps': 4,
        'state_input_topic': '/custom/local_odom', 'delay_throttle': False}}}))
    before = original.read_bytes()
    filename = resolved_delay_file(str(original), '8,9,8,9')
    try:
        p = delay_parameters(filename)
        assert (p['state_lower_steps'], p['state_upper_steps'],
                p['control_lower_steps'], p['control_upper_steps']) == (8,9,8,9)
        assert p['state_input_topic'] == '/custom/local_odom'
        assert p['sample_period'] == .05
        assert p['delay_throttle'] is False
        assert original.read_bytes() == before
    finally:
        Path(filename).unlink()
    assert resolved_delay_file(str(original)) == str(original)


def test_hold_override_is_saved_in_effective_profile(tmp_path):
    original = tmp_path / 'original.yaml'
    original.write_text('vehicle_delay:\n  ros__parameters:\n    sample_period: 0.05\n')
    effective = Path(resolved_delay_file(str(original), odom_hold_timeout='1.0'))
    try:
        assert delay_parameters(effective)['odom_hold_timeout'] == 1.0
        assert delay_parameters(original)['odom_hold_timeout'] == 0.0
        with pytest.raises(ValueError, match='between 0 and 1.00'):
            resolved_delay_file(str(original), odom_hold_timeout='1.01')
    finally:
        effective.unlink()
