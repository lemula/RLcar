from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Generic, Optional, TypeVar


T = TypeVar("T")


@dataclass
class DelayGenerator:
    delay_freq: int
    ub: int
    lb: int
    dis_mode: int = 2
    seed_scale: int = 1000
    last_delay_size: int = field(init=False)

    def __post_init__(self) -> None:
        if self.delay_freq <= 0:
            raise ValueError("delay_freq must be positive.")
        if self.lb < 0 or self.ub < self.lb:
            raise ValueError("Require 0 <= lb <= ub.")
        self.last_delay_size = self.lb

    def step(self, clock: int, dk_normal_dis: Optional[int] = None) -> int:
        if clock == 0:
            self.last_delay_size = self.lb
            return self.last_delay_size
        if clock % self.delay_freq != 0:
            return self.last_delay_size
        if self.dis_mode == 1:
            if dk_normal_dis is None:
                raise ValueError("dk_normal_dis is required when dis_mode == 1.")
            act_delay_size = int(dk_normal_dis)
        else:
            rng = random.Random(clock * self.seed_scale + 1)
            act_delay_size = rng.randint(self.lb, self.ub)
        act_delay_size = max(self.lb, min(self.ub, act_delay_size))
        if act_delay_size > self.last_delay_size + 1:
            act_delay_size = self.last_delay_size + 1
        self.last_delay_size = act_delay_size
        return self.last_delay_size


@dataclass
class DelayBuffer(Generic[T]):
    lb: int
    ub: int
    initial_value: T
    buffer: Deque[T] = field(init=False)

    def __post_init__(self) -> None:
        if self.lb < 0 or self.ub < self.lb:
            raise ValueError("Require 0 <= lb <= ub.")
        self.buffer = deque([self.initial_value] * (self.ub + 1), maxlen=self.ub + 1)

    def push_and_get(self, value: T, delay_size: int) -> T:
        if delay_size < self.lb or delay_size > self.ub:
            raise ValueError(f"delay_size {delay_size} outside [{self.lb}, {self.ub}].")
        self.buffer.appendleft(value)
        return self.buffer[delay_size]


@dataclass
class DelayedChannel(Generic[T]):
    name: str
    generator: DelayGenerator
    buffer: DelayBuffer[T]

    def step(self, clock: int, value: T, dk_normal_dis: Optional[int] = None) -> tuple[T, int]:
        delay_size = self.generator.step(clock=clock, dk_normal_dis=dk_normal_dis)
        delayed_value = self.buffer.push_and_get(value=value, delay_size=delay_size)
        return delayed_value, delay_size


@dataclass
class DelaySystem(Generic[T]):
    state_channel: DelayedChannel[T]
    control_channel: DelayedChannel[T]


def create_delay_system(
    sensor_delay_lb: int,
    sensor_delay_ub: int,
    control_delay_lb: int,
    control_delay_ub: int,
    delay_freq: int,
    initial_state: T,
    initial_control: T,
    sensor_dis_mode: int = 2,
    control_dis_mode: int = 2,
) -> DelaySystem[T]:
    state_channel = DelayedChannel(
        name="state_to_controller",
        generator=DelayGenerator(delay_freq=delay_freq, ub=sensor_delay_ub, lb=sensor_delay_lb, dis_mode=sensor_dis_mode),
        buffer=DelayBuffer(lb=sensor_delay_lb, ub=sensor_delay_ub, initial_value=initial_state),
    )
    control_channel = DelayedChannel(
        name="controller_to_actuator",
        generator=DelayGenerator(delay_freq=delay_freq, ub=control_delay_ub, lb=control_delay_lb, dis_mode=control_dis_mode),
        buffer=DelayBuffer(lb=control_delay_lb, ub=control_delay_ub, initial_value=initial_control),
    )
    return DelaySystem(state_channel=state_channel, control_channel=control_channel)
