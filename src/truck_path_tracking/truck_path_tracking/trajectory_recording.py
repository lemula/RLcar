"""Testable continuity checks for trajectory recording."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RecordingSample:
    stamp: float
    x: float
    y: float
    yaw: float = 0.0
    speed: float = 0.0


class RecordingContinuityGuard:
    """Reject odometry discontinuities before they enter a saved path."""

    def __init__(
        self,
        max_interval: float,
        max_step: float,
        max_implied_speed: float,
    ) -> None:
        if not math.isfinite(max_interval) or max_interval <= 0.0:
            raise ValueError("max_interval must be finite and positive")
        if not math.isfinite(max_step) or max_step <= 0.0:
            raise ValueError("max_step must be finite and positive")
        if (
            not math.isfinite(max_implied_speed)
            or max_implied_speed <= 0.0
        ):
            raise ValueError(
                "max_implied_speed must be finite and positive"
            )
        self.max_interval = max_interval
        self.max_step = max_step
        self.max_implied_speed = max_implied_speed
        self.previous: RecordingSample | None = None

    def reset(self) -> None:
        self.previous = None

    def check(self, sample: RecordingSample) -> str | None:
        """Return an invalidation reason, or ``None`` for a valid sample."""
        values = (
            sample.stamp,
            sample.x,
            sample.y,
            sample.yaw,
            sample.speed,
        )
        if not all(math.isfinite(value) for value in values):
            return "odometry contains a non-finite path value"

        previous = self.previous
        self.previous = sample
        if previous is None:
            return None

        dt = sample.stamp - previous.stamp
        if dt <= 0.0:
            return f"odometry timestamp did not advance (dt={dt:.6f}s)"
        if dt > self.max_interval:
            return (
                f"odometry interval {dt:.3f}s exceeds "
                f"{self.max_interval:.3f}s"
            )

        step = math.hypot(sample.x - previous.x, sample.y - previous.y)
        if step > self.max_step:
            return (
                f"odometry step {step:.3f}m exceeds "
                f"{self.max_step:.3f}m"
            )

        implied_speed = step / dt
        if implied_speed > self.max_implied_speed:
            return (
                f"implied odometry speed {implied_speed:.3f}m/s exceeds "
                f"{self.max_implied_speed:.3f}m/s"
            )
        return None
