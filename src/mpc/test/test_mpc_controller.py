"""Verify LTV-MPC sign symmetry, curvature feedforward equilibrium, and constraint enforcement."""
import math

import numpy as np
import pytest

from mpc.controller import LtvMpcController, MpcConfig
from mpc.route import Route


def _make_straight_route(tmp_path):
    p = tmp_path / 'straight.yaml'
    lines = ['frame_id: tracking_local', 'waypoints:']
    for i in range(101):
        lines.append(f'  - {{x: {i * 0.1:.3f}, y: 0.0, yaw: 0.0}}')
    p.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return Route(str(p))


def _make_circle_route(tmp_path, radius=3.0):
    p = tmp_path / 'circle.yaml'
    lines = ['frame_id: tracking_local', 'waypoints:']
    for i in range(121):
        s = i * 0.05
        theta = s / radius
        x = radius * math.sin(theta)
        y = radius * (1.0 - math.cos(theta))
        lines.append(f'  - {{x: {x:.6f}, y: {y:.6f}, yaw: {theta:.6f}}}')
    p.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return Route(str(p))


def test_mpc_left_right_symmetry_and_slew_constraint(tmp_path):
    route = _make_straight_route(tmp_path)
    cfg = MpcConfig()
    ctrl_l = LtvMpcController(cfg)
    ctrl_r = LtvMpcController(cfg)

    res_l = ctrl_l.solve(
        route=route, station_m=0.5, ey_m=0.20, heading_rad=0.0, speed_mps=0.47, wheel_rad=0.0, prev_cmd_rad=0.0
    )
    res_r = ctrl_r.solve(
        route=route, station_m=0.5, ey_m=-0.20, heading_rad=0.0, speed_mps=0.47, wheel_rad=0.0, prev_cmd_rad=0.0
    )
    # Left offset must steer right (< 0), right offset must steer left (> 0)
    assert res_l.steering_rad < -0.005
    assert res_r.steering_rad > 0.005
    assert res_r.steering_rad == pytest.approx(-res_l.steering_rad, abs=1e-5)
    assert abs(res_l.steering_rad) <= cfg.max_step_rad + 1e-6
    assert res_l.solve_time_ms < 20.0


def test_mpc_holds_exact_equilibrium_on_constant_curvature_arc(tmp_path):
    radius = 3.0
    route = _make_circle_route(tmp_path, radius=radius)
    cfg = MpcConfig(wheelbase=0.51)
    ctrl = LtvMpcController(cfg)
    eq_steer = math.atan(cfg.wheelbase / radius)

    res = ctrl.solve(
        route=route,
        station_m=1.0,
        ey_m=0.0,
        heading_rad=0.0,
        speed_mps=0.47,
        wheel_rad=eq_steer,
        prev_cmd_rad=eq_steer,
    )
    assert res.steering_rad == pytest.approx(eq_steer, abs=1e-3)
