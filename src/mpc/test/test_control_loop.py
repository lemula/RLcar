"""Verify MpcControlLoop live safety guards, delay handling, and realistic-lag closed-loop tracking."""
import math

import pytest

from mpc.control import MpcControlLoop
from mpc.controller import LtvMpcController, MpcConfig
from mpc.route import KNOWN_ROUTES, Route
from mpc.simulate import run_simulation


def _step(loop, k, *, enabled=True, sent=0.0, x=0.0, y=0.0, yaw=0.0, vx=0.0, adc=0.0):
    dt = loop.cfg.control_dt
    sample = (10**9 + (k + 1) * int(dt * 1e9), x, y, yaw, vx, 0.0, 0.0, adc)
    return loop.update(sample, sent, enabled, k * dt, odom=k)


def test_standstill_warmup_enable_and_disable_fault():
    route = Route('4s.yaml')
    loop = MpcControlLoop(route, LtvMpcController(MpcConfig()), bounds=(2, 2, 0, 0))
    for k in range(3):
        st, _ = _step(loop, k, enabled=False)
        assert st['reason'] == ('ready_to_enable' if k == 2 else 'observation_warmup')
    st, delayed = _step(loop, 3, enabled=True)
    assert st['reason'] == 'tracking'
    assert delayed == 1
    assert st['state_steps'] == 2
    assert st['speed_gate_mps'] == 0.15
    assert st['raw_steering_rad'] == pytest.approx(-math.radians(st['physical_target_deg']))
    with pytest.raises(ValueError, match='safety disabled'):
        _step(loop, 4, enabled=False)


def test_live_guard_stops_immediately_on_excessive_cross_track():
    route = Route('4s.yaml')
    loop = MpcControlLoop(route, LtvMpcController(MpcConfig()), bounds=(4, 8, 4, 8))
    for k in range(12):
        _step(loop, k, enabled=k >= 10)
    with pytest.raises(ValueError, match='live path distance'):
        _step(loop, 12, enabled=True, y=0.55)


@pytest.mark.parametrize('path_name', ['4s.yaml', '1lane.yaml', '5right.yaml', '6tanh.yaml'])
def test_realistic_servo_lag_closed_loop_finishes_accurately(path_name):
    res = run_simulation(
        path_name,
        delay=(0, 0, 0, 0),
        plant_speed=0.47,
        plant_wheelbase=0.49,
        plant_servo_tau_s=0.22,
        supervisor_rate_radps=0.40,
    )
    assert res['reason'] == 'goal_reached', res
    assert res['rmse_m'] < 0.05, res
    assert res['max_ey_m'] < 0.12, res


def test_all_six_routes_load_cleanly():
    for name in KNOWN_ROUTES:
        route = Route(name)
        assert len(route.s) >= 3
        assert route.s[-1] > 0.0
