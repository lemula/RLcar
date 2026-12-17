"""Verify runtime base controller selection (MPC, Pure Pursuit, PID), signs, and gate modes."""
import math

import numpy as np
import pytest

from eth_mpc_gate.base_controllers import (
    PurePursuitConfig,
    resolve_base_controller_name,
)
from eth_mpc_gate.fusion import GatedController, load_fusion_network
from eth_mpc_gate.route import Route


def test_base_controller_aliases_and_validation():
    assert resolve_base_controller_name('mpc') == 'mpc'
    assert resolve_base_controller_name('MPC') == 'mpc'
    assert resolve_base_controller_name('pure_pursuit') == 'pure_pursuit'
    assert resolve_base_controller_name('pp') == 'pure_pursuit'
    assert resolve_base_controller_name('pure-pursuit') == 'pure_pursuit'
    assert resolve_base_controller_name('pid') == 'pid'
    with pytest.raises(ValueError, match='Unknown base_controller'):
        resolve_base_controller_name('unknown_ctrl')


def _make_straight_route(tmp_path):
    path = tmp_path / 'straight.yaml'
    lines = ['frame_id: tracking_local', 'waypoints:']
    for i in range(81):
        x = i * 0.1
        lines.append(f'  - {{x: {x:.3f}, y: 0.0, yaw: 0.0}}')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return Route(str(path))


@pytest.mark.parametrize('base_name', ['mpc', 'pure_pursuit', 'pp', 'pid'])
def test_steering_sign_left_offset_steers_right(base_name, tmp_path):
    """On a straight route, left offset (ey > 0) must steer right (< 0) and right offset steer left (> 0)."""
    route = _make_straight_route(tmp_path)
    net = load_fusion_network()

    ctrl_l = GatedController(net, route, target_speed_mps=0.45, base_controller=base_name, gate_mode='base')
    _, out_l, info_l = ctrl_l.act(
        station=0.5, x=0.5, y=0.20, yaw=0.0, ey=0.20, heading=0.0,
        vx=0.45, vy=0.0, yaw_rate=0.0, wheel_deg=0.0,
    )
    assert info_l['base_deg'] < -0.5, f'{base_name} steered wrong sign for +ey: {info_l["base_deg"]}'
    assert out_l < -0.5
    assert abs(out_l) <= 5.0

    ctrl_r = GatedController(net, route, target_speed_mps=0.45, base_controller=base_name, gate_mode='base')
    _, out_r, info_r = ctrl_r.act(
        station=0.5, x=0.5, y=-0.20, yaw=0.0, ey=-0.20, heading=0.0,
        vx=0.45, vy=0.0, yaw_rate=0.0, wheel_deg=0.0,
    )
    assert info_r['base_deg'] > 0.5, f'{base_name} steered wrong sign for -ey: {info_r["base_deg"]}'
    assert out_r > 0.5
    assert out_r == pytest.approx(-out_l, abs=1e-4)


@pytest.mark.parametrize('base_name', ['mpc', 'pure_pursuit', 'pid'])
def test_gate_modes_respect_alpha_contract(base_name):
    route = Route('1lane.yaml')
    net = load_fusion_network()

    outputs = {}
    for mode in ('mix', 'base', 'eth', 'half'):
        ctrl = GatedController(net, route, target_speed_mps=0.45, base_controller=base_name, gate_mode=mode)
        _, _, info = ctrl.act(
            station=1.0, x=1.0, y=0.15, yaw=0.05, ey=0.15, heading=0.05,
            vx=0.45, vy=0.0, yaw_rate=0.0, wheel_deg=0.0,
        )
        outputs[mode] = info

    assert 0.0 < outputs['mix']['alpha'] < 1.0
    assert outputs['base']['alpha'] == pytest.approx(1.0)
    assert outputs['eth']['alpha'] == pytest.approx(0.0)
    assert outputs['half']['alpha'] == pytest.approx(0.5)
    assert outputs['base']['fused_deg'] == pytest.approx(outputs['base']['base_deg'], abs=1e-5)
    assert outputs['eth']['fused_deg'] == pytest.approx(outputs['eth']['eth_deg'], abs=1e-5)


def test_pure_pursuit_guided_path_option():
    route = Route('4s.yaml')
    net = load_fusion_network()
    c_raw = GatedController(
        net, route, target_speed_mps=0.45, base_controller='pure_pursuit',
        pp_config=PurePursuitConfig(use_guided_path=False),
    )
    c_guided = GatedController(
        net, route, target_speed_mps=0.45, base_controller='pure_pursuit',
        pp_config=PurePursuitConfig(use_guided_path=True),
    )
    _, _, i_raw = c_raw.act(
        station=2.0, x=float(route.xy[20, 0]), y=float(route.xy[20, 1]), yaw=float(route.yaw[20]),
        ey=0.0, heading=0.0, vx=0.45, vy=0.0, yaw_rate=0.0, wheel_deg=0.0,
    )
    _, _, i_guided = c_guided.act(
        station=2.0, x=float(route.xy[20, 0]), y=float(route.xy[20, 1]), yaw=float(route.yaw[20]),
        ey=0.0, heading=0.0, vx=0.45, vy=0.0, yaw_rate=0.0, wheel_deg=0.0,
    )
    assert math.isfinite(i_raw['base_raw_deg'])
    assert math.isfinite(i_guided['base_raw_deg'])
    assert not np.isclose(i_raw['base_raw_deg'], i_guided['base_raw_deg'], atol=1e-4)
