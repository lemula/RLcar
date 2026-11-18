"""The original history_target input protocol, using SI units at the API."""

from collections import deque
import math

import numpy as np


FEATURE_NAMES = (
    "heading_error_rad", "heading_error_delta_rad",
    "preview_error_m", "preview_error_delta_m",
    "reference_curvature_per_m", "sent_control_rad", "sent_control_delta_rad",
    "previous_residual_rad", "speed_mps", "yaw_rate_radps", "base_command_rad",
)
FEATURE_SCALES = (.3, .03, .3, .03, 1., .4, .1, .4, .5, .5, .4)


class ObservationHistory:
    """Build normalized oldest-to-newest history; no control decisions are made."""

    def __init__(self, window_len: int = 24):
        if isinstance(window_len, bool) or not isinstance(window_len, int) or window_len <= 0:
            raise ValueError("window_len must be a positive integer")
        self.window_len = window_len
        self.reset()

    def reset(self):
        self.history = deque(maxlen=self.window_len)
        self.previous = None

    def step(self, *, heading_error_rad: float, preview_error_m: float,
             reference_curvature_per_m: float, sent_control_rad: float,
             previous_residual_rad: float, speed_mps: float,
             yaw_rate_radps: float, base_command_rad: float) -> np.ndarray:
        """Supply last sent total steering/residual and this step's available state."""
        values = (
            heading_error_rad, preview_error_m, reference_curvature_per_m,
            sent_control_rad, previous_residual_rad, speed_mps,
            yaw_rate_radps, base_command_rad,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("All observation signals must be finite")
        heading_delta = preview_delta = sent_delta = 0.
        if self.previous is not None:
            heading_delta = (heading_error_rad - self.previous[0] + math.pi) % (2 * math.pi) - math.pi
            preview_delta = preview_error_m - self.previous[1]
            sent_delta = sent_control_rad - self.previous[2]
        frame = np.asarray([
            heading_error_rad, heading_delta, preview_error_m, preview_delta,
            reference_curvature_per_m, sent_control_rad, sent_delta,
            previous_residual_rad, speed_mps, yaw_rate_radps, base_command_rad,
        ], dtype=np.float32) / np.asarray(FEATURE_SCALES, dtype=np.float32)
        if not np.isfinite(frame).all():
            raise ValueError("Observation exceeds float32 range")
        if self.previous is None:
            self.history.extend(frame.copy() for _ in range(self.window_len))
        else:
            self.history.append(frame)
        self.previous = (heading_error_rad, preview_error_m, sent_control_rad)
        return np.concatenate(self.history)
