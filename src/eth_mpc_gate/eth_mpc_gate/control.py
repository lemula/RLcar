"""Live safety guards, full-frame observation delay line, and gated control loop."""
import math

import numpy as np
from vehicle_delay.core import DelayLine, DelaySpec, Sample

from .fusion import DT, GatedController
from .route import Route, wrap

MAX_DELAY = 15


def validate_bounds(bounds):
    values = tuple(int(v) for v in bounds)
    if len(values) != 4:
        raise ValueError('delay_bounds must have 4 integers: ho1,ho2,hi1,hi2')
    for lo, hi in (values[:2], values[2:]):
        if lo < 0 or lo > hi:
            raise ValueError('invalid delay bounds')
        if hi > MAX_DELAY:
            raise ValueError(f'eth_mpc_gate supports 0..{MAX_DELAY} delay steps per channel')
    return values


class ControlLoop:
    """Real-time safety guards + delayed physical observation + V3 gated fusion."""

    def __init__(
        self,
        route: Route,
        controller: GatedController,
        bounds=(0, 0, 0, 0),
        *,
        steering_sign: float = -1.0,
    ):
        if steering_sign not in (-1.0, 1.0):
            raise ValueError('steering_sign must be -1.0 or 1.0')
        self.route = route
        self.controller = controller
        self.bounds = validate_bounds(bounds)
        self.steering_sign = float(steering_sign)
        self.line = DelayLine(DelaySpec(*self.bounds[:2], update_steps=1, seed_scale=1000))
        self.reset()

    def reset(self) -> None:
        self.line.reset()
        self.route.reset()
        self.controller.reset()
        self.active = False
        self.tick_id = 0
        self.last_motion = None
        self.last_time = None
        self.last_stamp = None
        self.ready = False

    def update(self, sample, sent_rad: float, enabled: bool, now: float, odom=None):
        """Process one 50 ms cycle.

        sample = (stamp_ns, x, y, yaw, vx, vy, yaw_rate, wheel_rad)
        """
        stamp, x, y, yaw, vx, vy, yaw_rate, wheel_rad = sample
        if not all(math.isfinite(v) for v in (x, y, yaw, vx, vy, yaw_rate, wheel_rad)):
            raise ValueError('non-finite sensor sample')
        if stamp <= 0 or vx < -0.05 or abs(wheel_rad) > math.radians(35.0):
            raise ValueError('invalid stamp, reverse speed, or wheel feedback out of range')
        if self.last_stamp is not None:
            dt_src = (stamp - self.last_stamp) * 1e-9
            if not 0.0 < dt_src <= 0.15:
                raise ValueError(f'odometry source gap {dt_src:.3f} s')
        self.last_stamp = stamp

        if self.last_time is not None and not 0.5 * DT <= now - self.last_time <= 1.5 * DT:
            raise ValueError('control interval outside 25..75 ms')
        self.last_time = now

        if self.active and not enabled:
            raise ValueError('safety disabled')
        if not math.isfinite(sent_rad) or abs(sent_rad) > math.radians(20.001):
            raise ValueError('invalid post-safety steering')
        if math.hypot(vx, vy) > 1.0:
            raise ValueError('excessive measured speed')

        if not self.active:
            if (
                math.hypot(x, y) > 0.15
                or abs(wrap(yaw)) > math.radians(15.0)
                or math.hypot(vx, vy) > 0.05
            ):
                raise ValueError('start pose or speed outside limits')
            if enabled and not self.ready:
                raise ValueError('enable before observation warmup')

        station, ey, heading_err, _, _ = self.route.measure(x, y, yaw)
        ref_x, ref_y, _ = self.route.interpolate_xy_yaw(station)
        distance = math.hypot(x - ref_x, y - ref_y)
        remaining = float(self.route.s[-1] - station)
        endpoint = math.hypot(x - self.route.xy[-1, 0], y - self.route.xy[-1, 1])
        if distance > 0.40 or abs(heading_err) > math.radians(45.0):
            raise ValueError('live path distance or heading limit')

        status = dict(
            station_m=station,
            remaining_m=remaining,
            goal_distance_m=endpoint,
            live_ey_m=float(ey),
            live_heading_rad=float(heading_err),
            live_speed_mps=float(vx),
            live_stamp_ns=int(stamp),
            base_controller=self.controller.base.name,
            gate_mode=self.controller.gate_mode,
        )

        if remaining <= 0.10:
            if endpoint > 0.15:
                raise ValueError('end of route outside goal radius')
            return dict(status, reason='goal_reached'), None

        wheel_deg = math.degrees(wheel_rad)
        obs_packet = (station, x, y, yaw, ey, heading_err, max(0.0, vx), vy, yaw_rate, wheel_deg, stamp, odom)
        self.tick_id += 1
        selected = self.line.step(Sample(self.tick_id, now, obs_packet))
        self.ready = selected is not None
        if not self.ready:
            return dict(status, reason='observation_warmup'), None

        (
            old_station,
            old_x,
            old_y,
            old_yaw,
            old_ey,
            old_heading,
            old_vx,
            old_vy,
            old_yaw_rate,
            old_wheel_deg,
            old_stamp,
            delayed_odom,
        ) = selected.value
        if not 0.0 <= now - selected.captured_at <= DT * self.bounds[1] + 0.10:
            raise ValueError('delayed sample exceeds budget')

        status.update(
            state_steps=self.tick_id - selected.sequence,
            observed_stamp_ns=int(old_stamp),
            observed_station_m=float(old_station),
        )
        if not enabled:
            return dict(status, reason='ready_to_enable'), delayed_odom

        if not self.active or vx >= 0.03:
            self.last_motion = now
        if now - self.last_motion > 2.0:
            raise ValueError('no forward motion for 2 s')
        self.active = True

        _, command_deg, info = self.controller.act(
            station=old_station,
            x=old_x,
            y=old_y,
            yaw=old_yaw,
            ey=old_ey,
            heading=old_heading,
            vx=old_vx,
            vy=old_vy,
            yaw_rate=old_yaw_rate,
            wheel_deg=old_wheel_deg,
        )
        raw_steering_rad = self.steering_sign * math.radians(command_deg)
        return (
            dict(
                status,
                reason='tracking',
                alpha=info['alpha'],
                gate_alpha_raw=info['gate_alpha_raw'],
                eth_update_fraction=info['eth_update_fraction'],
                base_raw_deg=info['base_raw_deg'],
                base_deg=info['base_deg'],
                mpc_deg=info['mpc_deg'],
                eth_deg=info['eth_deg'],
                fused_deg=info['fused_deg'],
                requested_delta_deg=info['requested_delta_deg'],
                physical_target_deg=info['physical_target_deg'],
                raw_steering_rad=float(raw_steering_rad),
                speed_gate_mps=0.15,
            ),
            delayed_odom,
        )
