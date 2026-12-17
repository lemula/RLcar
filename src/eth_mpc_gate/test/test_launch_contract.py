"""Verify eth_mpc_gate.launch.py safety contracts and runtime base_controller wiring without hardware."""
import importlib.util
from pathlib import Path
from unittest.mock import Mock

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext
import pytest


def _load_launch_module():
    launch_file = Path(get_package_share_directory('eth_mpc_gate')) / 'launch' / 'eth_mpc_gate.launch.py'
    spec = importlib.util.spec_from_file_location('eth_mpc_gate_launch', launch_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _configure(overrides=None, *, mock_node=True, mock_port=True):
    module = _load_launch_module()
    if mock_node:
        module.Node = lambda **kwargs: kwargs
    if mock_port:
        module._check_serial_port = Mock()
    ctx = LaunchContext()
    merged = module.defaults()
    merged.update(overrides or {})
    for k, v in merged.items():
        ctx.launch_configurations[k] = v
    return module.configure(ctx)


@pytest.mark.parametrize(
    'base_arg,expected',
    [('mpc', 'mpc'), ('pure_pursuit', 'pure_pursuit'), ('pp', 'pure_pursuit'), ('pid', 'pid')],
)
def test_disarmed_launch_accepts_base_controller_and_never_opens_serial(base_arg, expected):
    actions = _configure({'base_controller': base_arg, 'record_experiment': 'false'})
    nodes = {a['name']: a for a in actions if isinstance(a, dict)}
    assert 'eth_mpc_gate_controller' in nodes
    assert 'stm32_serial_bridge' not in nodes
    assert 'tracking_safety_supervisor' not in nodes

    override_dict = nodes['eth_mpc_gate_controller']['parameters'][-1]
    assert override_dict['base_controller'] == expected
    assert override_dict['output_enabled'] is False


@pytest.mark.parametrize('lag,expected_topic', [('0,0,0,0', '/truck/cmd_steering_angle'), ('4,8,4,8', '/delay/actuation/steering_angle')])
def test_armed_launch_wiring_with_pure_pursuit_and_delay(lag, expected_topic):
    actions = _configure(
        {
            'base_controller': 'pure_pursuit',
            'gate_mode': 'mix',
            'path_file': '1lane.yaml',
            'near_zero_delay': lag,
            'output_enabled': 'true',
            'start_serial_bridge': 'true',
            'serial_dry_run': 'false',
            'manual_hardware_estop_ack': 'true',
            'fixed_throttle': '0.15',
            'record_experiment': 'false',
        }
    )
    nodes = {a['name']: a for a in actions if isinstance(a, dict)}
    ctrl = nodes['eth_mpc_gate_controller']['parameters'][-1]
    assert ctrl['base_controller'] == 'pure_pursuit'
    assert ctrl['gate_mode'] == 'mix'
    assert ctrl['delay_bounds'] == [int(x) for x in lag.split(',')]

    safety = nodes['tracking_safety_supervisor']['parameters'][-1]
    assert safety['start_enabled'] is False

    bridge = nodes['stm32_serial_bridge']['parameters'][-1]
    assert bridge['steering_topic'] == expected_topic
    assert bridge['throttle_topic'] == '/truck/cmd_throttle'
    assert bridge['max_steering_deg'] == 20.0
    assert 'flock' in nodes['stm32_serial_bridge']['prefix']

    if lag == '0,0,0,0':
        assert 'vehicle_delay' not in nodes
    else:
        assert nodes['vehicle_delay']['parameters'][-1]['state_upper_steps'] == 0
        assert nodes['vehicle_delay']['parameters'][-1]['control_upper_steps'] == 8


def test_rejects_invalid_base_controller_and_unsafe_hardware_flags():
    with pytest.raises(ValueError, match='Unknown base_controller'):
        _configure({'base_controller': 'lqr'})
    with pytest.raises(ValueError, match='hardware mode requires'):
        _configure({'output_enabled': 'true'})
    with pytest.raises(ValueError, match='disabled eth_mpc_gate launch'):
        _configure({'output_enabled': 'false', 'start_serial_bridge': 'true'})
    with pytest.raises(ValueError, match='fixed_throttle'):
        _configure({'fixed_throttle': '0.35'})
    with pytest.raises(ValueError, match='model_speed_mps'):
        _configure({'model_speed_mps': '0.60'})
