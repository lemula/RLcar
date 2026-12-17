"""Verify mpc.launch.py safety contracts, delay wiring, and parameter overrides without hardware."""
import importlib.util
from pathlib import Path
from unittest.mock import Mock

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext
import pytest


def _load_launch_module():
    launch_file = Path(get_package_share_directory('mpc')) / 'launch' / 'mpc.launch.py'
    spec = importlib.util.spec_from_file_location('mpc_launch', launch_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _configure(overrides=None):
    module = _load_launch_module()
    module.Node = lambda **kwargs: kwargs
    module._check_serial_port = Mock()
    ctx = LaunchContext()
    merged = module.defaults()
    merged.update(overrides or {})
    for k, v in merged.items():
        ctx.launch_configurations[k] = v
    return module.configure(ctx)


def test_disarmed_launch_never_opens_serial_or_safety():
    actions = _configure({'path_file': '1lane.yaml', 'record_experiment': 'false'})
    nodes = {a['name']: a for a in actions if isinstance(a, dict)}
    assert 'mpc_tracking_controller' in nodes
    assert 'stm32_serial_bridge' not in nodes
    assert 'tracking_safety_supervisor' not in nodes
    ctrl = nodes['mpc_tracking_controller']['parameters'][-1]
    assert ctrl['output_enabled'] is False
    assert ctrl['horizon'] == 25
    assert ctrl['actuator_tau_s'] == pytest.approx(0.20)


@pytest.mark.parametrize(
    'lag,expected_topic',
    [('0,0,0,0', '/truck/cmd_steering_angle'), ('4,8,4,8', '/delay/actuation/steering_angle')],
)
def test_armed_launch_wires_supervisor_bridge_and_optional_delay(lag, expected_topic):
    actions = _configure(
        {
            'path_file': '4s.yaml',
            'near_zero_delay': lag,
            'max_steering_rate_radps': '0.40',
            'output_enabled': 'true',
            'start_serial_bridge': 'true',
            'serial_dry_run': 'false',
            'manual_hardware_estop_ack': 'true',
            'fixed_throttle': '0.15',
            'record_experiment': 'false',
        }
    )
    nodes = {a['name']: a for a in actions if isinstance(a, dict)}
    assert nodes['tracking_safety_supervisor']['parameters'][-1]['start_enabled'] is False
    assert nodes['tracking_safety_supervisor']['parameters'][-1]['max_steering_rate'] == pytest.approx(0.40)
    assert nodes['stm32_serial_bridge']['parameters'][-1]['steering_topic'] == expected_topic
    assert 'flock' in nodes['stm32_serial_bridge']['prefix']
    if lag == '0,0,0,0':
        assert 'vehicle_delay' not in nodes
    else:
        assert nodes['vehicle_delay']['parameters'][-1]['state_upper_steps'] == 0
        assert nodes['vehicle_delay']['parameters'][-1]['control_upper_steps'] == 8


def test_rejects_unsafe_hardware_flags():
    with pytest.raises(ValueError, match='hardware mode requires'):
        _configure({'output_enabled': 'true'})
    with pytest.raises(ValueError, match='disabled mpc launch'):
        _configure({'output_enabled': 'false', 'start_serial_bridge': 'true'})
    with pytest.raises(ValueError, match='fixed_throttle'):
        _configure({'fixed_throttle': '0.30'})
