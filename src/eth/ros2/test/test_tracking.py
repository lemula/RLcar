"""No launch actions executed and no motion topics published by these tests."""
import importlib.util
import math
from pathlib import Path
from unittest.mock import Mock

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext
import numpy as np
import pytest
import rclpy
from std_msgs.msg import Bool
from vehicle_delay.core import CommandSession, DelaySpec

from eth_shadow.adapter import ROUTES, Shadow, Template
from eth_shadow.control import Loop
from eth_shadow.policy import Student, model_dir
from eth_shadow.tracker import Tracker


def logic(name='1lane.yaml', bounds=(0, 0, 0, 0)):
    return Loop(Shadow(Template(name), Student(model_dir())), bounds)


def step(loop, k, *, enabled=True, sent=0., x=0., y=0., yaw=0., vx=0., adc=0.):
    sample = (10**9 + k*50000000, x, y, yaw, vx, 0., 0., adc)
    return loop.update(sample, sent, enabled, k*.05, odom=k)


@pytest.mark.parametrize('name', ROUTES)
def test_standstill_and_first_action(name):
    loop = logic(name)
    result, _ = step(loop, 0, enabled=False)
    assert result['reason'] == 'ready_to_enable' and 'speed_gate_mps' not in result
    result, _ = step(loop, 1)
    assert result['reason'] == 'tracking'
    assert result['speed_gate_mps'] == .15 and result['raw'][4] == 0.
    assert result['raw_steering_rad'] == pytest.approx(-math.radians(result['physical_target_deg']))
    assert abs(result['physical_target_deg']) <= 5.
    with pytest.raises(ValueError, match='disabled'):
        step(loop, 2, enabled=False)


def test_full_frame_delay_and_current_post_safety_command():
    loop = logic(bounds=(2, 2, 8, 9))
    for k in range(3):
        status, _ = step(loop, k, enabled=False, y=.001*k, adc=math.radians(k))
        assert status['reason'] == ('ready_to_enable' if k == 2 else 'observation_warmup')
    a, odom = step(loop, 3, sent=-math.radians(3), adc=math.radians(5), y=.004)
    assert odom == 1 and a['state_steps'] == 2
    assert a['raw'][:2] == pytest.approx([.001, .02])
    assert a['raw'][7:9] == pytest.approx([1., 3.])
    assert a['live_ey_m'] == pytest.approx(.004)
    assert abs(a['physical_target_deg']-3) <= 5.


def test_variable_hold_skip_and_stop():
    loop = logic(bounds=(2, 7, 4, 8))
    relay = CommandSession(DelaySpec(4, 8, 1, 2000))
    selected = []
    for k in range(80):
        active = k >= 10
        status, odom = step(loop, k, enabled=active, vx=.15 if k>10 else 0.)
        if active:
            selected.append(odom)
            assert 2 <= k-odom <= 7
            result = relay.step(status['raw_steering_rad'], .15, k*.05, True)
            if relay.ready:
                assert 4 <= relay.sequence-relay.selected.sequence <= 8
                assert result[1] == .15
    assert min(np.diff(selected)) == 0 and max(np.diff(selected)) > 1
    assert relay.step(.1, .15, 4., False) == (0., 0.)
    assert not relay.ready and relay.selected is None
    loop.reset()
    assert not loop.active and not loop.model.history and not loop.ready


def test_live_guard_precedes_delayed_observation():
    loop = logic(bounds=(8, 9, 8, 9))
    for k in range(14):
        step(loop, k, enabled=k>=11)
    with pytest.raises(ValueError, match='live path'):
        step(loop, 14, y=.5)


def test_recurrent_uses_sensor_yaw_rate_with_irregular_odom():
    from unittest.mock import Mock
    guided = Mock()
    guided.act.return_value = (1., 1., np.zeros(41, np.float32))
    loop = Loop(Shadow(Template('4s.yaml'), None), (0, 0, 0, 0), guided)
    def update(stamp, time, enabled):
        return loop.update((stamp, 0., 0., 0., 0., 0., .03, 0.), 0., enabled, time)
    update(1000000000, 0., False)
    update(1081000000, .05, True)
    update(1092000000, .10, True)
    assert guided.act.call_args.args[3] == pytest.approx(.03)
    with pytest.raises(ValueError, match='source gap'):
        update(1250000000, .15, True)


def test_recurrent_uses_one_delayed_observation_for_guide_and_policy():
    guided = Mock()
    guided.act.return_value = (1., 1., np.zeros(41, np.float32))
    loop = Loop(Shadow(Template('4s.yaml'), None), (8, 10, 8, 10), guided)
    stamps, observations = [], []
    for k in range(45):
        stamp = 10**9+k*50000000
        stamps.append(stamp)
        x = .003*k
        sample = (stamp, x, 0., 0., .04 if k<=12 else .15, 0., .002*k, .003*k)
        status, delayed = loop.update(sample, 0., k>=12, k*.05, k)
        observations.append(status['station_m'])
        if k >= 12:
            assert status['reason'] == 'tracking'
            assert 8 <= k-delayed <= 10
            assert status['observed_stamp_ns'] == stamps[delayed]
            assert status['observed_station_m'] == pytest.approx(observations[delayed])
            args = guided.act.call_args.args
            assert args[0] == pytest.approx(observations[delayed])
            assert args[3] == pytest.approx(.002*delayed)
            assert args[4] == pytest.approx(math.degrees(.003*delayed))
            assert status['station_m'] > args[0]


def test_goal_on_live_pose_and_no_false_figure_eight_goal():
    loop = logic('38.yaml')
    step(loop, 0, enabled=False)
    status, _ = step(loop, 1)
    assert status['reason'] == 'tracking'
    loop.model.path.station = loop.model.path.s[-1]-.02
    status, _ = step(loop, 2)
    assert status['reason'] == 'goal_reached' and 'speed_gate_mps' not in status


@pytest.mark.parametrize('bad', [dict(vx=-.1), dict(sent=math.nan), dict(vx=1.1),
                                  dict(adc=.8), dict(y=.41), dict(yaw=1.)])
def test_bad_input(bad):
    loop = logic()
    step(loop, 0, enabled=False)
    step(loop, 1)
    with pytest.raises(ValueError):
        step(loop, 2, **bad)


def test_no_motion_timeout_and_limits():
    loop = logic()
    step(loop, 0, enabled=False)
    loop.model.infer = lambda raw: 5.
    s, _ = step(loop, 1, sent=-math.radians(19))
    assert s['physical_target_deg'] == 20.
    with pytest.raises(ValueError, match='no forward motion'):
        for k in range(2, 45):
            step(loop, k)


def test_default_controller_has_no_actuators():
    rclpy.init(args=[])
    n = Tracker()
    try:
        assert not n.actuators and not n.output_enabled
        assert not any(pub.topic_name.startswith(('/truck/', '/tracking/raw_')) for pub in n.publishers)
        n.tick()
        assert 'origin' in n.details['reason']
        n.loop.active = True
        n.output_enabled = True
        n.send = Mock()
        n.callback_for('wheel_ok')(Bool(data=False))
        assert n.fault and not n.loop.active
        n.send.assert_called_once_with()
        n.tick()
        assert n.details['reason'] == n.fault
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


@pytest.fixture
def launch_file():
    path = Path(get_package_share_directory('eth_shadow'))/'launch'/'eth_tracking.launch.py'
    spec = importlib.util.spec_from_file_location('eth_launch', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    # Construct action objects only. No bridge, receiver, service or process starts.
    m.check_port = Mock()
    return m


def actions(m, **args):
    ctx = LaunchContext()
    ctx.launch_configurations.update(dict(m.defaults(), **args))
    return [a for a in m.configure(ctx)]


@pytest.mark.parametrize('overrides', [dict(output_enabled='true'), dict(start_serial_bridge='true'),
    dict(serial_dry_run='false'), dict(path_file='../bad'), dict(near_zero_delay='8,7,0,0'),
    dict(near_zero_delay='0,0,0,16'), dict(fixed_throttle='nan'), dict(fixed_throttle='0.21')])
def test_reject_launch(launch_file, overrides):
    with pytest.raises(ValueError):
        actions(launch_file, **overrides)
    launch_file.check_port.assert_not_called()


def test_launch_graph(launch_file):
    m = launch_file
    assert len(actions(m)) == 2
    m.check_port.assert_not_called()
    cfg = dict(output_enabled='true', start_serial_bridge='true', serial_dry_run='false',
               fixed_throttle='0.15', start_state_receive='true', manual_hardware_estop_ack='true')
    for bounds, count in [('0,0,0,0', 6), ('4,8,0,0', 6), ('0,0,8,8', 7), ('8,9,8,9', 7)]:
        graph = actions(m, near_zero_delay=bounds, **cfg)
        assert len(graph) == count
    assert m.check_port.call_count == 4
    for key, bad in [('manual_hardware_estop_ack', 'false'), ('fixed_throttle', '0.0')]:
        with pytest.raises(ValueError):
            actions(m, **{**cfg, key: bad})


def test_actuation_wiring_without_processes(launch_file):
    m = launch_file
    m.Node = lambda **kwargs: kwargs
    for lag, topic in [('0,0,0,0', '/truck/cmd_steering_angle'),
                       ('4,8,8,9', '/delay/actuation/steering_angle')]:
        graph = actions(m, output_enabled='true', start_serial_bridge='true',
                        serial_dry_run='false', manual_hardware_estop_ack='true',
                        fixed_throttle='0.15', near_zero_delay=lag)
        params = {a['name']: a['parameters'][-1] for a in graph if isinstance(a, dict)}
        assert params['tracking_safety_supervisor']['start_enabled'] is False
        assert params['tracking_safety_supervisor']['pose_timeout'] == .25
        assert params['stm32_serial_bridge']['steering_topic'] == topic
        assert params['stm32_serial_bridge']['throttle_topic'] == '/truck/cmd_throttle'
        assert params['stm32_serial_bridge']['command_timeout'] == .25
        assert params['eth_tracking_controller']['delay_bounds'] == list(map(int, lag.split(',')))
        if lag == '0,0,0,0':
            assert 'vehicle_delay' not in params
        else:
            assert params['vehicle_delay']['state_upper_steps'] == 0
            assert params['vehicle_delay']['control_upper_steps'] == 9
            assert params['vehicle_delay']['odom_hold_timeout'] == 0.
            assert not params['vehicle_delay']['delay_throttle']


def test_busy_port_prevents_actions(launch_file):
    launch_file.check_port.side_effect = RuntimeError('busy')
    with pytest.raises(RuntimeError, match='busy'):
        actions(launch_file, output_enabled='true', start_serial_bridge='true',
                serial_dry_run='false', manual_hardware_estop_ack='true', fixed_throttle='0.15')


@pytest.mark.parametrize('path', ['1lane.yaml', '5right.yaml', '6tanh.yaml'])
def test_launch_defaults_to_eth_1214_with_two_delay_channels(launch_file, path):
    m = launch_file
    m.Node = lambda **kwargs: kwargs
    model = '/home/orin24/RLcar/src/eth/ros2/models/eth_1214'
    graph = actions(m, output_enabled='true', start_serial_bridge='true',
                    serial_dry_run='false', manual_hardware_estop_ack='true',
                    fixed_throttle='0.15', path_file=path,
                    near_zero_delay='8,10,8,10')
    params = {a['name']: a['parameters'][-1] for a in graph if isinstance(a, dict)}
    assert params['eth_tracking_controller']['model_dir'] == model
    assert params['eth_tracking_controller']['path_file'] == path
    with pytest.raises(ValueError, match='eth_1214 supports'):
        actions(m, path_file='2u.yaml')
    pp4 = actions(m, path_file='2u.yaml', model_dir='pp4')
    tracker = next(a for a in pp4 if isinstance(a, dict))
    assert tracker['parameters'][-1]['model_dir'] == ''
    assert params['eth_tracking_controller']['delay_bounds'] == [8, 10, 8, 10]
    assert params['vehicle_delay']['state_upper_steps'] == 0
    assert params['vehicle_delay']['control_upper_steps'] == 10
    assert params['stm32_serial_bridge']['steering_topic'] == '/delay/actuation/steering_angle'
