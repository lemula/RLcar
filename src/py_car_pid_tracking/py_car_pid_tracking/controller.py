"""Adapt py_car's two-error PID to SI odometry and a bounded real-car path."""

from dataclasses import dataclass
import math

import numpy as np

from truck_path_tracking.path_utils import (
    Waypoint, cumulative_lengths, curvature_at, recompute_yaws,
    remove_near_duplicates,
)

from .vendor.common import TrackingError, VehicleState, wrap_to_pi
from .vendor.pid_controller import build_pid_controller, compute_pid_command
from .vendor.preview_error import preview_lateral_error
from .vendor.tracking_logic import find_preview_index


PID_GAIN_PARAMETERS = (
    'kp_preview', 'ki_preview', 'kd_preview',
    'kp_yaw', 'ki_yaw', 'kd_yaw',
    'kff_curvature',
)


@dataclass(frozen=True)
class PidSettings:
    preview_distance: float = 0.5
    wheelbase: float = 0.51
    steer_limit_deg: float = 20.0
    kp_yaw: float = 0.25
    ki_yaw: float = 0.0
    kd_yaw: float = 0.0
    kp_preview: float = 0.55
    ki_preview: float = 0.0
    kd_preview: float = 0.01
    kff_curvature: float = 0.0
    integral_limit: float = 8.0
    max_preview_error: float = 0.5
    max_heading_error_deg: float = 45.0
    goal_tolerance: float = 0.15
    search_ahead_segments: int = 120
    search_back_segments: int = 5
    matching_heading_weight: float = 0.5

    def __post_init__(self):
        values = [v for key, v in vars(self).items()
                  if key not in {'search_ahead_segments', 'search_back_segments'}]
        if not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError('PID parameters must be finite and nonnegative')
        for key in ['preview_distance', 'wheelbase', 'steer_limit_deg',
                    'integral_limit', 'max_preview_error',
                    'max_heading_error_deg', 'goal_tolerance']:
            if getattr(self, key) <= 0:
                raise ValueError(f'{key} must be positive')
        if not self.steer_limit_deg <= 30 or not self.max_heading_error_deg <= 180:
            raise ValueError('angle limits exceed the current real-car contract')
        if self.search_ahead_segments < 1 or self.search_back_segments < 0:
            raise ValueError('invalid segment search window')


    @property
    def gains(self):
        return {name: getattr(self, name) for name in PID_GAIN_PARAMETERS}


@dataclass(frozen=True)
class TrackingResult:
    error: TrackingError
    steering_rad: float
    remaining_m: float
    goal_reached: bool


def prepare_path(points):
    if len(points) < 2 or not all(
            math.isfinite(v) for point in points for v in (point.x, point.y, point.yaw)):
        raise ValueError('path requires at least two finite waypoints')
    points = remove_near_duplicates(
        [Waypoint(p.x, p.y, p.yaw, p.speed) for p in points], 1e-6)
    if len(points) < 2:
        raise ValueError('path collapsed to one point')
    recompute_yaws(points)
    return {
        'x': np.array([p.x for p in points]),
        'y': np.array([p.y for p in points]),
        'yaw': np.array([p.yaw for p in points]),
        'curvature': np.array([curvature_at(points, i) for i in range(len(points))]),
        's': np.array(cumulative_lengths(points)),
    }


class PreviewPidTracker:
    def __init__(self, points, settings):
        self.settings = settings
        self.path = prepare_path(points)
        self.preview_index = 0
        self.rear_index = 0
        self.goal_reached = False
        self.pid = build_pid_controller(
            speed=0.0, wheelbase=settings.wheelbase,
            steer_limit_deg=settings.steer_limit_deg,
            **settings.gains)
        self.pid.preview_distance = settings.preview_distance
        self.pid.integral_limit = settings.integral_limit

    def reset_integrators(self):
        self.pid.yaw_integral = 0.0
        self.pid.preview_integral = 0.0
        self.pid.last_yaw_error_deg = 0.0
        self.pid.last_preview_error = 0.0

    def _match(self, x, y, yaw, last_index):
        p, cfg = self.path, self.settings
        return find_preview_index(
            p['x'], p['y'], p['yaw'], p['curvature'], p['s'],
            x, y, yaw, last_index,
            search_window=cfg.search_ahead_segments,
            backtrack_window=cfg.search_back_segments,
            heading_weight=cfg.matching_heading_weight)

    def update(self, x, y, yaw, dt, active=True):
        if not all(math.isfinite(v) for v in (x, y, yaw, dt)) or dt <= 0:
            raise ValueError('invalid pose or control interval')
        cfg, p = self.settings, self.path
        # Low-speed real-car mode assumes beta=0; velocity is not a PID input.
        state = VehicleState(x, y, yaw, 0.0, 0.0, 0.0, 0.0, 0.0)
        preview_x = x + cfg.preview_distance * math.cos(state.yaw)
        preview_y = y + cfg.preview_distance * math.sin(state.yaw)
        idx, rx, ry, ref_yaw, curvature = self._match(
            preview_x, preview_y, yaw, self.preview_index)
        self.preview_index = idx
        error = TrackingError(
            idx, preview_x, preview_y, rx, ry, ref_yaw, curvature, 0.0,
            wrap_to_pi(yaw - ref_yaw),
            preview_lateral_error(rx, ry, ref_yaw, preview_x, preview_y), 0.0)
        if abs(error.preview_error) > cfg.max_preview_error:
            raise ValueError('preview_error_limit')
        if abs(error.heading_error) > math.radians(cfg.max_heading_error_deg):
            raise ValueError('heading_error_limit')
        ridx, rear_ref_x, rear_ref_y, _, _ = self._match(x, y, yaw, self.rear_index)
        self.rear_index = ridx
        segment = max(0, min(len(p['x']) - 2, ridx - 1))
        rear_s = p['s'][segment] + math.hypot(
            rear_ref_x - p['x'][segment], rear_ref_y - p['y'][segment])
        remaining = max(0.0, float(p['s'][-1] - rear_s))
        distance_to_goal = math.hypot(x - p['x'][-1], y - p['y'][-1])
        self.goal_reached |= (remaining <= cfg.goal_tolerance
                              and distance_to_goal <= cfg.goal_tolerance)
        endpoint_progress = ((x - p['x'][-1]) * math.cos(float(p['yaw'][-1]))
                             + (y - p['y'][-1]) * math.sin(float(p['yaw'][-1])))
        if (not self.goal_reached and remaining <= 1e-6
                and endpoint_progress >= 0.0):
            # Rear axle passed the final tangent plane outside the goal radius.
            # Never keep a fixed throttle on while driving away from the goal.
            raise ValueError('path_end_passed')
        if self.goal_reached:
            self.reset_integrators()
            return TrackingResult(error, 0.0, remaining, True)
        self.pid.sample_time = dt
        integrals = self.pid.yaw_integral, self.pid.preview_integral
        steering_deg = compute_pid_command(
            math.degrees(error.heading_error), error.preview_error,
            error.ref_curvature, self.pid)
        if not active:
            # Keep derivative history current without winding up while disabled.
            self.pid.yaw_integral, self.pid.preview_integral = integrals
        return TrackingResult(error, math.radians(steering_deg), remaining, False)
