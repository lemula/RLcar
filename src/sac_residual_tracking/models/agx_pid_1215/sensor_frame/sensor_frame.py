"""Build the 13 raw ETH v2 sensor fields at each 50 ms source sample."""

import math
from types import SimpleNamespace

import numpy as np

from training_source.Assets.control.eth.carsim import PathProjection
from training_source.Assets.control.eth.protocol import FEATURES, measurement_frame


SENSOR_FEATURE_NAMES = (*FEATURES[:8], *FEATURES[9:])


class SensorFrameEncoder:
    """Project rear-axle samples and encode them before any transport delay."""

    def __init__(self, path):
        self.path = path
        self.reset()

    def reset(self):
        self.projection = PathProjection(self.path)
        self.previous_error = None

    def step(self, *, x_m, y_m, yaw_rad, vx_mps, vy_mps, yaw_rate_radps, wheel_feedback_rad):
        if not all(math.isfinite(value) for value in
                   (x_m, y_m, yaw_rad, vx_mps, vy_mps, yaw_rate_radps, wheel_feedback_rad)):
            raise ValueError("Sensor inputs must be finite")
        state = SimpleNamespace(x=x_m, y=y_m, yaw=yaw_rad)
        ey, heading, _ = self.projection.measure(state)
        true_frame = measurement_frame(
            ey, heading, self.projection.preview(vx_mps), self.previous_error, 0.,
            beta=math.atan2(vy_mps, max(abs(vx_mps), .1)), yaw_rate=yaw_rate_radps,
            speed_mps=vx_mps, wheel_feedback_deg=math.degrees(wheel_feedback_rad),
        )
        self.previous_error = ey, heading
        # The local sent command is inserted by the receiver at its decision tick.
        return np.concatenate((true_frame[:8], true_frame[9:]))
