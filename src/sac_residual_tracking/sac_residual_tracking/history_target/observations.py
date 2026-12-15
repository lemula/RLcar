"""Normalized Actor observation histories, using SI units at the API."""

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
PATH_FEATURE_NAMES = (
    'measurement_age_s', 'path_curvature_ahead_025m', 'path_curvature_ahead_055m',
    'path_curvature_ahead_085m', 'distance_to_endpoint_capped_m',
)
PATH_FEATURE_SCALES = (.75, 1., 1., 1., 1.)
PATH_TARGET_PROTOCOL = 'history_path_target'
PATH_CURVATURE_OFFSETS_M = (.25, .55, .85)
PATH_DISTANCE_CAP_M = 2.0


def path_observation_features(path, reference_index, measurement_age_s):
    """Sample curvature along the path from the delayed PID preview match."""
    arc_lengths = path['s']
    if not 0 <= reference_index < len(arc_lengths):
        raise ValueError('invalid observation reference path index')
    reference_s = arc_lengths[reference_index]
    curvature = np.interp(reference_s + np.asarray(PATH_CURVATURE_OFFSETS_M),
                          arc_lengths, path['curvature'])
    remaining = min(PATH_DISTANCE_CAP_M, arc_lengths[-1] - reference_s)
    return (measurement_age_s, *curvature, remaining)


class ObservationHistory:
    """Build normalized oldest-to-newest history; no control decisions are made."""

    def __init__(self, window_len: int = 24, *, path_target=False):
        if isinstance(window_len, bool) or not isinstance(window_len, int) or window_len <= 0:
            raise ValueError("window_len must be a positive integer")
        self.window_len = window_len
        self.scales = np.asarray(FEATURE_SCALES + (PATH_FEATURE_SCALES if path_target else ()),
                                 dtype=np.float32)
        self.reset()

    def reset(self):
        self.history = deque(maxlen=self.window_len)
        self.previous = None

    def step(self, *, heading_error_rad: float, preview_error_m: float,
             reference_curvature_per_m: float, sent_control_rad: float,
             previous_residual_rad: float, speed_mps: float,
             yaw_rate_radps: float, base_command_rad: float, path_features=()) -> np.ndarray:
        """Supply last sent total steering/residual and this step's available state."""
        values = (
            heading_error_rad, preview_error_m, reference_curvature_per_m,
            sent_control_rad, previous_residual_rad, speed_mps,
            yaw_rate_radps, base_command_rad, *path_features,
        )
        if len(path_features) != len(self.scales) - len(FEATURE_SCALES):
            raise ValueError("Incorrect number of path observation signals")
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
            previous_residual_rad, speed_mps, yaw_rate_radps, base_command_rad, *path_features,
        ], dtype=np.float32) / self.scales
        if not np.isfinite(frame).all():
            raise ValueError("Observation exceeds float32 range")
        if self.previous is None:
            self.history.extend(frame.copy() for _ in range(self.window_len))
        else:
            self.history.append(frame)
        self.previous = (heading_error_rad, preview_error_m, sent_control_rad)
        return np.concatenate(self.history)
