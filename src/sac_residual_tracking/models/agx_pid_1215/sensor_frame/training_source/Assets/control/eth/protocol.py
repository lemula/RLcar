"""Shared timing, feature order, steering and reward contracts."""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

DT = .05
WINDOW = 16  # Current frame and 15 previous control ticks.
MAX_DELAY = 15
STEER_LIMIT = 30.
DELTA_LIMIT = 5.
LATENT = 16
FORMAT = 'eth-privileged-increment-v2'
PREVIEW_S = (0., .25, .5, .75, 1.)
FEATURES = ('ey_m', 'ey_rate_mps', 'heading_rad', 'heading_rate_radps', 'beta_rad',
            'yaw_rate_radps', 'speed_mps', 'wheel_feedback_deg', 'previous_sent_deg') + tuple(
                f'curvature_{int(t*1000)}ms_inv_m' for t in PREVIEW_S)
SCALE = np.array([1., 2., math.radians(10), math.radians(30), math.radians(5),
                  math.radians(30), 10., STEER_LIMIT, STEER_LIMIT] + [.05]*len(PREVIEW_S), dtype=np.float32)
OBS = len(FEATURES)
PRIV_FEATURES = FEATURES[:8]+FEATURES[9:]+tuple(
    f'sent_lag_{i}_deg' for i in range(1, MAX_DELAY+1))+('actuator_delay_steps',)
PRIV_SCALE = np.array([*SCALE[:8], *SCALE[9:], *([STEER_LIMIT]*MAX_DELAY), MAX_DELAY], dtype=np.float32)
PRIV = len(PRIV_FEATURES)
DELAYS = ((0, 0, 0, 0), (2, 7, 2, 7), (4, 8, 4, 8), (6, 8, 6, 8),
          (8, 9, 8, 9), (10, 15, 10, 15))


def wrap(angle):
    return (angle+math.pi) % (2*math.pi)-math.pi


@dataclass(frozen=True)
class Case:
    scene: int
    speed_kmh: int
    bounds: tuple
    seeds: tuple
    hold: int = 12
    start_fraction: float = 0.
    offset_m: float = 0.
    seconds: int = 0
    segment_m: float = 0.
    heading_rad: float = 0.

    @property
    def key(self):
        delay = '-'.join(map(str, self.bounds))
        return f's{self.scene}_v{self.speed_kmh}_d{delay}_h{self.hold}_{self.seeds[0]}_{self.seeds[1]}'


class DelaySchedule:
    def __init__(self, case):
        self.bounds = (case.bounds[:2], case.bounds[2:])
        if (len(case.bounds) != 4 or not all(0 <= lo <= hi <= MAX_DELAY for lo, hi in self.bounds)
                or len(case.seeds) != 2 or case.hold < 1):
            raise ValueError('Bad sensor/actuator delay settings')
        self.rng = [np.random.default_rng(seed) for seed in case.seeds]
        self.hold = case.hold
        self.current = self.target = tuple(lo for lo, _ in self.bounds)

    def advance(self, tick):
        if (tick-1) % self.hold == 0:
            self.target = tuple(int(rng.integers(lo, hi+1)) for rng, (lo, hi) in zip(self.rng, self.bounds))
        # No reordering: increasing delay may hold the old sample, not replay an older one.
        self.current = tuple(min(old+1, target) for old, target in zip(self.current, self.target))
        return self.current


def steering_command(previous_deg, requested_delta_deg, limit=STEER_LIMIT):
    if not math.isfinite(requested_delta_deg) or not -limit <= previous_deg <= limit:
        raise ValueError('Invalid steering request or accumulator')
    delta = float(np.clip(requested_delta_deg, -DELTA_LIMIT, DELTA_LIMIT))
    sent = float(np.clip(previous_deg+delta, -limit, limit))
    return sent, sent-previous_deg


def received_command(previous, new_command, delay):
    if not 0 <= delay <= len(previous):
        raise ValueError('Command delay exceeds history')
    return new_command if delay == 0 else previous[delay-1]


def frame(state, ey, heading, curvature, previous_error, previous_sent):
    return measurement_frame(ey, heading, curvature, previous_error, previous_sent, beta=state.beta,
                             yaw_rate=state.yaw_rate, speed_mps=state.vx/3.6,
                             wheel_feedback_deg=state.steering_feedback_deg)


def measurement_frame(ey, heading, curvature, previous_error, previous_sent, *, beta, yaw_rate,
                      speed_mps, wheel_feedback_deg):
    rates = (0., 0.) if previous_error is None else (
        (ey-previous_error[0])/DT, wrap(heading-previous_error[1])/DT)
    return np.asarray([ey, rates[0], heading, rates[1], beta, yaw_rate, speed_mps,
                       wheel_feedback_deg, previous_sent, *curvature], dtype=np.float32)


class ObservationHistory:
    """Age physical measurements together, never the locally sent command."""

    def __init__(self):
        self.sensor = deque(maxlen=MAX_DELAY+1)
        self.student = deque(maxlen=WINDOW)

    def push(self, true_frame, delays, sent):
        sensor_delay, actuator_delay = delays
        if not 0 <= actuator_delay <= MAX_DELAY or len(sent) != MAX_DELAY:
            raise ValueError('Invalid actuator delay or queue')
        student = self.push_student(true_frame, sensor_delay)
        # Use the actual actuator queue, newest first, before issuing this tick's command.
        privileged = np.array([*true_frame[:8], *true_frame[9:], *sent, actuator_delay], np.float32)/PRIV_SCALE
        if not np.isfinite(privileged).all():
            raise FloatingPointError('Nonfinite observation')
        return student, student[-1].copy(), privileged

    def push_student(self, true_frame, sensor_delay):
        if not 0 <= sensor_delay <= MAX_DELAY or true_frame.shape != (OBS,):
            raise ValueError('Invalid frame or sensor delay')
        if not self.sensor:
            self.sensor.extend([true_frame.copy()]*(MAX_DELAY+1))
        else:
            self.sensor.appendleft(true_frame.copy())
        delayed = self.sensor[sensor_delay].copy()
        delayed[8] = true_frame[8]
        current = delayed/SCALE
        if not np.isfinite(current).all():
            raise FloatingPointError('Nonfinite observation')
        if not self.student:
            self.student.extend([current]*WINDOW)
        else:
            self.student.append(current)
        return np.stack(self.student)


@dataclass(frozen=True)
class RewardWeights:
    wy: float = 1.5
    wpsi: float = .8
    wy_rate: float = .1
    wpsi_rate: float = .05
    wincrement: float = .05
    ws: float = .3
    we: float = .5
    success: float = 30.
    failure: float = 30.

    def __post_init__(self):
        if not all(math.isfinite(v) and v >= 0 for v in vars(self).values()):
            raise ValueError('Reward weights must be finite and nonnegative')


def tracking_outcome(ey, heading, station, path_length):
    lost = abs(ey) > 6. or abs(heading) > math.pi/3
    return not lost and station >= path_length-.15, lost


def reward_terms(weights, ey_before, ey, heading, ey_rate, heading_rate, delta_deg, ds,
                 ref_mps, *, success, failure):
    if success and failure:
        raise ValueError('Success and failure are mutually exclusive')
    if ref_mps <= 0:
        raise ValueError('Expected forward reference speed')
    progress = float(np.clip(ds/(ref_mps*DT), -1., 1.))
    return dict(lateral=weights.wy*math.exp(-(ey/.3)**2),
                heading=weights.wpsi*math.exp(-(heading/math.radians(5))**2),
                lateral_rate=-weights.wy_rate*ey_rate**2,
                heading_rate=-weights.wpsi_rate*(heading_rate/math.radians(20))**2,
                increment=-weights.wincrement*delta_deg**2, progress=weights.ws*progress,
                improvement=weights.we*(abs(ey_before)-abs(ey)),
                success=weights.success*int(success), failure=-weights.failure*int(failure))
