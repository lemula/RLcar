"""Bounded residual steering fusion in degrees."""
import math

import numpy as np

class ResidualState:
    def __init__(self, limit_deg=2.0, step_deg=0.1):
        if not all(math.isfinite(x) and x > 0 for x in (limit_deg, step_deg)):
            raise ValueError('residual bounds must be finite and positive')
        self.limit, self.step = limit_deg, step_deg
        self.reset()

    def reset(self):
        self.residual = 0.0

    def fuse(self, base_deg, action_deg, total_limit_deg):
        if not all(math.isfinite(v) for v in (base_deg, action_deg, total_limit_deg)):
            raise ValueError('non-finite SAC/PID output')
        if total_limit_deg <= 0:
            raise ValueError('invalid total steering limit')
        target = float(np.clip(action_deg, -self.limit, self.limit))
        self.residual = float(np.clip(target, self.residual-self.step,
                                      self.residual+self.step))
        return float(np.clip(base_deg+self.residual, -total_limit_deg, total_limit_deg))
