"""The seven-feature CarSim contract and bounded residual fusion (degrees)."""
from collections import deque
import math

import numpy as np

FEATURES = ['heading_error_rad', 'heading_error_delta_rad', 'preview_error_m',
            'preview_error_delta_m', 'applied_command_deg',
            'applied_command_delta_deg', 'curvature_per_m']


class ResidualState:
    def __init__(self, limit_deg=2.0, step_deg=0.1):
        if not all(math.isfinite(x) and x > 0 for x in (limit_deg, step_deg)):
            raise ValueError('residual bounds must be finite and positive')
        self.limit, self.step = limit_deg, step_deg
        self.reset()

    def reset(self):
        self.history = deque(maxlen=8)
        self.previous = None
        self.residual = 0.0

    def observation(self, heading, preview, command_deg, curvature):
        current = (heading, preview, command_deg)
        if not all(math.isfinite(v) for v in (*current, curvature)):
            raise ValueError('non-finite SAC feature')
        diff = (0.0, 0.0, 0.0) if self.previous is None else tuple(
            v - old for v, old in zip(current, self.previous))
        feature = np.asarray([heading, diff[0], preview, diff[1],
                              command_deg, diff[2], curvature], dtype=np.float32)
        if not np.isfinite(feature).all():
            raise ValueError('SAC feature exceeds float32 range')
        self.previous = current
        if not self.history:
            self.history.extend(feature.copy() for _ in range(8))
        else:
            self.history.append(feature)
        return np.concatenate(self.history)

    def fuse(self, base_deg, action_deg, total_limit_deg):
        if not all(math.isfinite(v) for v in (base_deg, action_deg, total_limit_deg)):
            raise ValueError('non-finite SAC/PID output')
        if total_limit_deg <= 0:
            raise ValueError('invalid total steering limit')
        target = float(np.clip(action_deg, -self.limit, self.limit))
        self.residual = float(np.clip(target, self.residual-self.step,
                                      self.residual+self.step))
        return float(np.clip(base_deg+self.residual, -total_limit_deg, total_limit_deg))
