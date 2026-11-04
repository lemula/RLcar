"""Testable longitudinal PID logic without ROS dependencies."""

from __future__ import annotations

from dataclasses import dataclass
import math


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


def fixed_throttle_for_target(
    target_speed: float,
    fixed_throttle: float,
    stop_target_threshold: float,
    max_throttle: float,
) -> float:
    """Return fixed forward throttle only while target speed requests motion."""
    values = (
        target_speed,
        fixed_throttle,
        stop_target_threshold,
        max_throttle,
    )
    if not all(math.isfinite(value) for value in values):
        return 0.0
    if target_speed <= max(stop_target_threshold, 0.0):
        return 0.0
    upper = clamp(max_throttle, 0.0, 1.0)
    return clamp(fixed_throttle, 0.0, upper)


@dataclass
class LongitudinalCommand:
    throttle: float
    error: float
    effort: float


class LongitudinalPid:
    """Forward-only PID: non-positive effort commands neutral throttle."""

    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        integral_limit: float,
        derivative_alpha: float,
    ) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = abs(integral_limit)
        self.derivative_alpha = clamp(derivative_alpha, 0.0, 1.0)
        self.integral = 0.0
        self.previous_error = None
        self.filtered_derivative = 0.0

    def reset(self) -> None:
        self.integral = 0.0
        self.previous_error = None
        self.filtered_derivative = 0.0

    def update(
        self,
        target_speed: float,
        measured_speed: float,
        dt: float,
        max_throttle: float,
        throttle_feedforward: float = 0.0,
    ) -> LongitudinalCommand:
        if not all(
            math.isfinite(value)
            for value in (target_speed, measured_speed, dt)
        ):
            self.reset()
            return LongitudinalCommand(0.0, 0.0, 0.0)

        dt = max(dt, 1.0e-4)
        error = target_speed - measured_speed
        if self.previous_error is None:
            raw_derivative = 0.0
        else:
            raw_derivative = (error - self.previous_error) / dt
        self.filtered_derivative = (
            self.derivative_alpha * raw_derivative
            + (1.0 - self.derivative_alpha) * self.filtered_derivative
        )

        candidate_integral = clamp(
            self.integral + error * dt,
            -self.integral_limit,
            self.integral_limit,
        )
        candidate_effort = (
            self.kp * error
            + self.ki * candidate_integral
            + self.kd * self.filtered_derivative
            + (throttle_feedforward if target_speed > 0.0 else 0.0)
        )
        # Any overspeed must return the signed actuator to its zero/middle
        # position. Feed-forward or accumulated integral must not keep driving
        # forward while the measured speed is already at or above the target.
        effort = (
            clamp(candidate_effort, 0.0, max_throttle)
            if error > 0.0
            else 0.0
        )

        # Conditional integration prevents wind-up into a saturated actuator.
        saturated_high = candidate_effort > max_throttle and error > 0.0
        saturated_low = candidate_effort < 0.0 and error < 0.0
        if not saturated_high and not saturated_low:
            self.integral = candidate_integral

        self.previous_error = error
        return LongitudinalCommand(
            throttle=effort,
            error=error,
            effort=effort,
        )
