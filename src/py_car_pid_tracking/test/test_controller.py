import math

import pytest

from truck_path_tracking.path_utils import Waypoint
from py_car_pid_tracking.controller import PidSettings, PreviewPidTracker, prepare_path


def straight(length=4.0):
    return [Waypoint(0.0, 0.0), Waypoint(length / 2, 0.0), Waypoint(length, 0.0)]


def test_preview_error_is_at_preview_point_and_heading_is_car_minus_path():
    tracker = PreviewPidTracker(straight(), PidSettings())
    result = tracker.update(0.0, 0.1, 0.2, 0.05)
    assert result.error.preview_error == pytest.approx(0.1 + 0.5 * math.sin(0.2))
    assert result.error.heading_error == pytest.approx(0.2)
    assert result.steering_rad < 0


def test_source_pid_gain_units_and_first_derivative_are_preserved():
    result = PreviewPidTracker(straight(), PidSettings()).update(0.0, 0.2, 0.0, 0.05)
    # Source PID: -(0.55 * 0.2 + 0.01 * (0.2 - 0.0) / 0.05) degrees.
    assert math.degrees(result.steering_rad) == pytest.approx(-0.15)


def test_heading_pid_uses_degrees_internally():
    cfg = PidSettings(kp_preview=0.0, kd_preview=0.0)
    result = PreviewPidTracker(straight(), cfg).update(0.0, 0.0, math.radians(10), 0.05)
    assert math.degrees(result.steering_rad) == pytest.approx(-2.5)


def test_zero_errors_produce_zero_steering():
    result = PreviewPidTracker(straight(), PidSettings()).update(0.0, 0.0, 0.0, 0.05)
    assert result.steering_rad == 0.0


def test_preview_reaching_path_end_does_not_stop_rear_axle_early():
    tracker = PreviewPidTracker(straight(1.0), PidSettings(preview_distance=0.5))
    result = tracker.update(0.6, 0.0, 0.0, 0.05)
    assert not result.goal_reached
    assert result.remaining_m == pytest.approx(0.4)
    result = tracker.update(0.9, 0.0, 0.0, 0.05)
    assert result.goal_reached and result.steering_rad == 0.0


def test_goal_latch_does_not_restart_after_small_pose_change():
    tracker = PreviewPidTracker(straight(1.0), PidSettings())
    assert tracker.update(0.9, 0.0, 0.0, 0.05).goal_reached
    assert tracker.update(0.8, 0.0, 0.0, 0.05).goal_reached


@pytest.mark.parametrize('x,y', [(4.1, 0.2), (4.3, 0.0), (4.0, 0.2)])
def test_rear_axle_passing_goal_outside_radius_must_stop(x, y):
    with pytest.raises(ValueError, match='path_end_passed'):
        PreviewPidTracker(straight(), PidSettings()).update(x, y, 0.0, 0.05)


def test_preview_past_goal_with_rear_axle_before_end_is_not_end_fault():
    result = PreviewPidTracker(straight(), PidSettings()).update(3.8, 0.2, 0.0, 0.05)
    assert not result.goal_reached


def test_disabled_controller_does_not_wind_up_integrals():
    tracker = PreviewPidTracker(straight(), PidSettings(ki_preview=1.0))
    for _ in range(50):
        tracker.update(0.0, 0.1, 0.0, 0.05, active=False)
    assert tracker.pid.preview_integral == 0.0
    tracker.update(0.0, 0.1, 0.0, 0.05, active=True)
    assert tracker.pid.preview_integral > 0
    tracker.reset_integrators()
    assert tracker.pid.preview_integral == 0.0


def test_saturation_prevents_integral_update():
    cfg = PidSettings(kp_preview=1000.0, ki_preview=1.0, kd_preview=0.0)
    tracker = PreviewPidTracker(straight(), cfg)
    result = tracker.update(0.0, 0.2, 0.0, 0.05)
    assert result.steering_rad == pytest.approx(-math.radians(20.0))
    assert tracker.pid.preview_integral == 0.0


@pytest.mark.parametrize('y,yaw,reason', [
    (0.6, 0.0, 'preview_error_limit'),
    (0.0, math.radians(50), 'heading_error_limit'),
])
def test_error_limits_reject_control(y, yaw, reason):
    with pytest.raises(ValueError, match=reason):
        PreviewPidTracker(straight(), PidSettings()).update(0.0, y, yaw, 0.05)


@pytest.mark.parametrize('dt', [0.0, -1.0, float('nan')])
def test_invalid_interval_rejected(dt):
    with pytest.raises(ValueError):
        PreviewPidTracker(straight(), PidSettings()).update(0.0, 0.0, 0.0, dt)


@pytest.mark.parametrize('points', [
    [Waypoint(0.0, 0.0)],
    [Waypoint(0.0, 0.0), Waypoint(0.0, 0.0)],
    [Waypoint(0.0, 0.0), Waypoint(float('nan'), 1.0)],
])
def test_invalid_paths_rejected(points):
    with pytest.raises(ValueError):
        prepare_path(points)


@pytest.mark.parametrize('kwargs', [
    {'preview_distance': 0.0}, {'kp_yaw': float('nan')},
    {'steer_limit_deg': 31.0}, {'search_ahead_segments': 0},
])
def test_invalid_settings_rejected(kwargs):
    with pytest.raises(ValueError):
        PidSettings(**kwargs)


def test_small_kinematic_closed_loop_turns_towards_straight_path():
    tracker = PreviewPidTracker(straight(20.0), PidSettings())
    x, y, yaw, dt = 0.0, 0.15, 0.0, 0.05
    initial = y
    for _ in range(800):
        result = tracker.update(x, y, yaw, dt)
        x += 0.15 * math.cos(yaw) * dt
        y += 0.15 * math.sin(yaw) * dt
        yaw += 0.15 / 0.51 * math.tan(result.steering_rad) * dt
    assert 0.0 < y < initial
