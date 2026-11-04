"""py_car step-delay semantics with explicit startup and command cancellation."""

from dataclasses import dataclass
import math
from typing import Any

from .vendor.delay import DelayBuffer, DelayGenerator


@dataclass(frozen=True)
class DelaySpec:
    lower_steps: int = 0
    upper_steps: int = 0
    update_steps: int = 1
    seed_scale: int = 1000

    def __post_init__(self):
        for name in ('lower_steps','upper_steps','update_steps','seed_scale'):
            if type(getattr(self, name)) is not int:
                raise ValueError(f'{name} must be an integer')
        if not 0 <= self.lower_steps <= self.upper_steps <= 2000:
            raise ValueError('require 0 <= lower_steps <= upper_steps <= 2000')
        if self.update_steps < 1 or self.seed_scale < 1:
            raise ValueError('update_steps and seed_scale must be positive')


@dataclass(frozen=True)
class Sample:
    sequence: int
    captured_at: float
    value: Any


class DelayLine:
    def __init__(self, spec):
        self.spec = spec
        self.reset()

    def reset(self):
        self.generator = DelayGenerator(
            delay_freq=self.spec.update_steps, lb=self.spec.lower_steps,
            ub=self.spec.upper_steps, seed_scale=self.spec.seed_scale)
        self.buffer = DelayBuffer(lb=self.spec.lower_steps,
                                  ub=self.spec.upper_steps, initial_value=None)
        self.clock = 0
        self.requested_steps = self.spec.lower_steps

    def step(self, sample):
        self.requested_steps = self.generator.step(self.clock)
        self.clock += 1
        return self.buffer.push_and_get(sample, self.requested_steps)


class CommandSession:
    """Delay a sampled steering/throttle pair; every stop clears the session."""

    def __init__(self, spec, delay_throttle=False):
        self.line = DelayLine(spec)
        self.delay_throttle = delay_throttle
        self.ready = False
        self.selected = None
        self.sequence = 0

    def stop(self):
        self.line.reset()
        self.ready = False
        self.selected = None
        self.sequence = 0
        return 0.0, 0.0

    def step(self, steering, throttle, now, permitted):
        if (not permitted or not all(math.isfinite(v) for v in (steering,throttle,now))
                or not 0 < throttle <= 1.0):
            return self.stop()
        self.sequence += 1
        self.selected = self.line.step(Sample(self.sequence,now,(steering,throttle)))
        self.ready = self.selected is not None
        if not self.ready:
            return 0.0, 0.0
        delayed_steering, delayed_throttle = self.selected.value
        return delayed_steering, delayed_throttle if self.delay_throttle else throttle
