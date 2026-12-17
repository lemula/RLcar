"""Verify ControlLoop live safety guards, full-frame observation delay, and multi-base closed loop."""
import math

import pytest

from eth_mpc_gate.control import ControlLoop
from eth_mpc_gate.fusion import DT, GatedController, load_fusion_network
from eth_mpc_gate.replay import simulate_kinematic
from eth_mpc_gate.route import KNOWN_ROUTES, Route


def _step(loop, k, *, enabled=True, sent=0.0, x=0.0, y=0.0, yaw=0.0, vx=0.0, adc=0.0):
    sample = (10**9 + (k + 1) * int(DT * 1e9), x, y, yaw, vx, 0.0, 0.0, adc)
    return loop.update(sample, sent, enabled, k * DT, odom=k)


@pytest.mark.parametrize('base_name', ['mpc', 'pure_pursuit', 'pid'])
def test_standstill_warmup_and_first_action(base_name):
    route = Route('4s.yaml')
    ctrl = GatedController(load_fusion_network(), route, target_speed_mps=0.45, base_controller=base_name)
    loop = ControlLoop(route, ctrl, bounds=(2, 2, 0, 0))

    for k in range(3):
        st, _ = _step(loop, k, enabled=False)
        assert st['reason'] == ('ready_to_enable' if k == 2 else 'observation_warmup')

    st, delayed_odom = _step(loop, 3, enabled=True, vx=0.0)
    assert st['reason'] == 'tracking'
    assert st['base_controller'] == base_name
    assert delayed_odom == 1
    assert st['state_steps'] == 2
    assert st['speed_gate_mps'] == 0.15
    assert st['raw_steering_rad'] == pytest.approx(-math.radians(st['physical_target_deg']))
    assert abs(st['physical_target_deg']) <= 5.0

    with pytest.raises(ValueError, match='safety disabled'):
        _step(loop, 4, enabled=False)


def test_live_guard_rejects_large_cross_track_immediately():
    route = Route('4s.yaml')
    ctrl = GatedController(load_fusion_network(), route, target_speed_mps=0.45, base_controller='pure_pursuit')
    loop = ControlLoop(route, ctrl, bounds=(8, 9, 8, 9))
    for k in range(12):
        _step(loop, k, enabled=k >= 10)
    with pytest.raises(ValueError, match='live path distance'):
        _step(loop, 12, enabled=True, y=0.50)


@pytest.mark.parametrize('route_name', KNOWN_ROUTES)
def test_all_six_rlcar_routes_load_with_v3_governor(route_name):
    route = Route(route_name)
    ctrl = GatedController(load_fusion_network(), route, target_speed_mps=0.45, base_controller='mpc')
    assert len(ctrl.s) >= 10
    assert ctrl.plan['s'][-1] > 0.0


@pytest.mark.parametrize('base_name', ['mpc', 'pure_pursuit', 'pid'])
def test_kinematic_closed_loop_finishes_1lane(base_name):
    res = simulate_kinematic('1lane.yaml', base_name, gate_mode='mix', delay=(0, 0, 0, 0), speed=0.45)
    assert res['reason'] == 'goal_reached', res
    assert res['rmse_m'] < 0.25
