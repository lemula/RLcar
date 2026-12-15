"""PP4 controller logic. No ROS publishers and no access to actuators."""
import math

import numpy as np
from vehicle_delay.core import DelayLine, DelaySpec, Sample

from .protocol import DT, MAX_DELAY, steering_command, wrap


def validate_bounds(values):
    if len(values) != 4:
        raise ValueError('expected state_min,state_max,control_min,control_max')
    for lo, hi in (values[:2], values[2:]):
        DelaySpec(lo, hi)
        if hi > MAX_DELAY:
            raise ValueError('PP4 supports 0..15 steps per channel')
    return tuple(values)


class Loop:
    """Live guards, delayed physical observation and local command feedback."""

    def __init__(self, model, bounds, guided=None):
        self.model = model
        self.bounds = validate_bounds(bounds)
        self.guided = guided
        self.line = DelayLine(DelaySpec(*self.bounds[:2], update_steps=1, seed_scale=1000))
        self.reset()

    def reset(self):
        self.line.reset()
        self.model.reset()
        if self.guided is not None:
            self.guided.reset()
        self.model.path.station = 0.
        self.active = False
        self.tick_id = 0
        self.last_motion = None
        self.last_time = None
        self.ready = False

    def update(self, sample, sent_rad, enabled, now, odom=None):
        stamp, x, y, yaw, vx, vy, _, _ = sample
        if self.last_time is not None and not .5*DT <= now-self.last_time <= 1.5*DT:
            raise ValueError('control interval outside 25..75 ms')
        self.last_time = now
        if self.active and not enabled:
            raise ValueError('safety disabled')
        if not math.isfinite(sent_rad) or abs(sent_rad) > math.radians(20.001):
            raise ValueError('invalid post-safety steering')
        if math.hypot(vx, vy) > 1.:
            raise ValueError('excessive measured speed')
        route = self.model.path
        if not self.active:
            if (math.hypot(x, y) > .15 or abs(wrap(yaw)) > math.radians(15)
                    or math.hypot(vx, vy) > .05):
                raise ValueError('start pose or speed outside limits')
            if enabled and not self.ready:
                raise ValueError('enable before observation warmup')
        # eth_1214 receives the measured yaw rate, not differentiated pose
        # errors. The 20 Hz controller timer is independent of sensor cadence.
        station, frame = self.model.observe(
            *sample, moving_only=False, use_error_rates=self.guided is None)
        ref = [np.interp(station, route.s, a) for a in route.xy.T]
        distance = math.hypot(x-ref[0], y-ref[1])
        remaining = float(route.s[-1]-station)
        endpoint = math.hypot(x-route.xy[-1, 0], y-route.xy[-1, 1])
        if distance > .40 or abs(frame[2]) > math.radians(45):
            raise ValueError('live path distance or heading limit')
        status = dict(station_m=station, remaining_m=remaining, goal_distance_m=endpoint,
                      live_ey_m=float(frame[0]), live_heading_rad=float(frame[2]),
                      live_speed_mps=vx, live_stamp_ns=stamp)
        # Stop at end of route even if lateral offset prevents meeting the goal.
        if remaining <= .10:
            if endpoint > .15:
                raise ValueError('end of route outside goal radius')
            return dict(status, reason='goal_reached'), None
        self.tick_id += 1
        selected = self.line.step(Sample(self.tick_id, now, (station, frame, stamp, odom)))
        self.ready = selected is not None
        if not self.ready:
            return dict(status, reason='observation_warmup'), None
        old_station, old, old_stamp, delayed = selected.value
        if not 0 <= now-selected.captured_at <= DT*self.bounds[1]+.10:
            raise ValueError('delayed sample exceeds budget')
        status.update(state_steps=self.tick_id-selected.sequence, observed_stamp_ns=old_stamp,
                      observed_station_m=old_station)
        if not enabled:
            return dict(status, reason='ready_to_enable'), delayed
        if not self.active or vx >= .03:
            self.last_motion = now
        if now-self.last_motion > 2.:
            raise ValueError('no forward motion for 2 s')
        self.active = True
        if self.guided is not None:
            requested, command, features = self.guided.act(
                old_station, float(old[0]), float(old[2]), float(old[5]),
                float(old[7]), float(old[6]))
            return dict(status, reason='tracking', raw=features.tolist(),
                        requested_delta_deg=requested, physical_target_deg=command,
                        raw_steering_rad=-math.radians(command), speed_gate_mps=.15), delayed
        # ADC is already converted to road-wheel convention by the serial bridge.
        # The local previous command instead comes from post-safety, pre-delay ROS.
        raw = old.copy()
        previous_deg = -math.degrees(sent_rad)
        raw[8] = previous_deg
        request = self.model.infer(raw)
        accumulated, _ = steering_command(previous_deg, request)
        command = max(-20., min(20., accumulated))
        return dict(status, reason='tracking', raw=raw.tolist(), requested_delta_deg=request,
                    physical_target_deg=command, raw_steering_rad=-math.radians(command),
                    speed_gate_mps=.15), delayed
