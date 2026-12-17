"""Live safety guards, full-frame observation delay line, and LTV-MPC control loop."""
from collections import deque
import math

from vehicle_delay.core import DelayLine, DelaySpec, Sample

from .controller import LtvMpcController, MpcConfig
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
            raise ValueError(f'mpc supports 0..{MAX_DELAY} delay steps per channel')
    return values


class MpcControlLoop:
    """Real-time safety guards + optional observation delay + LTV-MPC controller."""

    def __init__(
        self,
        route: Route,
        controller: LtvMpcController,
        bounds=(0, 0, 0, 0),
        *,
        steering_sign: float = -1.0,
        max_cross_track_error: float = 0.45,
        max_heading_error_deg: float = 45.0,
        goal_tolerance_m: float = 0.15,
        goal_remaining_m: float = 0.10,
        delay_compensation_mode: str = 'none',
    ):
        if steering_sign not in (-1.0, 1.0):
            raise ValueError('steering_sign must be -1.0 or 1.0')
        if delay_compensation_mode not in ('none', 'odom_age'):
            raise ValueError('delay_compensation_mode must be none or odom_age')
        self.route = route
        self.controller = controller
        self.cfg: MpcConfig = controller.config
        self.bounds = validate_bounds(bounds)
        self.steering_sign = float(steering_sign)
        self.max_cte = float(max_cross_track_error)
        self.max_heading_rad = math.radians(float(max_heading_error_deg))
        self.goal_tolerance_m = float(goal_tolerance_m)
        self.goal_remaining_m = float(goal_remaining_m)
        self.delay_compensation_mode = delay_compensation_mode
        self.line = DelayLine(DelaySpec(*self.bounds[:2], update_steps=1, seed_scale=1000))
        self._cmd_history = deque(maxlen=64)
        self.reset()

    def reset(self) -> None:
        self.line.reset()
        self.route.reset()
        self.controller.reset()
        self._cmd_history.clear()
        self.active = False
        self.tick_id = 0
        self.last_motion = None
        self.last_time = None
        self.last_stamp = None
        self.ready = False

    def _roll_forward_pose(self, x, y, yaw, vx, wheel_rad, obs_age_s):
        """Optional kinematic roll-forward when delay_compensation_mode == 'odom_age'."""
        dt = self.cfg.control_dt
        steps = int(round(obs_age_s / dt))
        steps = max(0, min(steps, len(self._cmd_history)))
        if steps == 0 or vx < 0.05:
            return x, y, yaw, wheel_rad
        L = self.cfg.wheelbase
        tau = self.cfg.actuator_tau_s
        alpha_w = 1.0 if tau <= 1e-6 else (1.0 - math.exp(-dt / tau))
        hist = list(self._cmd_history)[-steps:]
        for cmd_rad in hist:
            wheel_rad = wheel_rad + alpha_w * (cmd_rad - wheel_rad)
            x += vx * math.cos(yaw) * dt
            y += vx * math.sin(yaw) * dt
            yaw = wrap(yaw + vx * math.tan(wheel_rad) / L * dt)
        return x, y, yaw, wheel_rad

    def update(self, sample, sent_rad: float, enabled: bool, now: float, odom=None):
        """Process one control step.

        sample = (stamp_ns, x, y, yaw, vx, vy, yaw_rate, wheel_rad)
        """
        dt = self.cfg.control_dt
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

        if self.last_time is not None and not 0.5 * dt <= now - self.last_time <= 1.5 * dt:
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
        if distance > self.max_cte or abs(heading_err) > self.max_heading_rad:
            raise ValueError('live path distance or heading limit')

        status = dict(
            station_m=station,
            remaining_m=remaining,
            goal_distance_m=endpoint,
            live_ey_m=float(ey),
            live_heading_rad=float(heading_err),
            live_speed_mps=float(vx),
            live_stamp_ns=int(stamp),
        )

        if remaining <= self.goal_remaining_m:
            if endpoint > self.goal_tolerance_m:
                raise ValueError('end of route outside goal radius')
            return dict(status, reason='goal_reached'), None

        obs_packet = (station, x, y, yaw, ey, heading_err, max(0.0, vx), wheel_rad, stamp, odom)
        self.tick_id += 1
        selected = self.line.step(Sample(self.tick_id, now, obs_packet))
        self.ready = selected is not None
        if not self.ready:
            return dict(status, reason='observation_warmup'), None

        old_station, old_x, old_y, old_yaw, old_ey, old_heading, old_vx, old_wheel_rad, old_stamp, delayed_odom = (
            selected.value
        )
        obs_age_s = now - selected.captured_at
        if not 0.0 <= obs_age_s <= dt * self.bounds[1] + 0.10:
            raise ValueError('delayed sample exceeds budget')

        status.update(
            state_steps=self.tick_id - selected.sequence,
            observed_stamp_ns=int(old_stamp),
            observed_station_m=float(old_station),
            obs_age_s=float(obs_age_s),
        )
        if not enabled:
            return dict(status, reason='ready_to_enable'), delayed_odom

        if not self.active or vx >= 0.03:
            self.last_motion = now
        if now - self.last_motion > 2.0:
            raise ValueError('no forward motion for 2 s')
        self.active = True

        ctrl_station, ctrl_ey, ctrl_heading, ctrl_wheel = old_station, old_ey, old_heading, old_wheel_rad
        if self.delay_compensation_mode == 'odom_age' and obs_age_s > 0.5 * dt:
            px, py, pyaw, ctrl_wheel = self._roll_forward_pose(old_x, old_y, old_yaw, old_vx, old_wheel_rad, obs_age_s)
            saved_station = self.route.station
            self.route.station = old_station
            ctrl_station, ctrl_ey, ctrl_heading, _, _ = self.route.measure(px, py, pyaw)
            self.route.station = saved_station

        # Anchor MPC slew-rate constraint to actual post-safety command in physical road-wheel convention
        prev_phys_rad = self.steering_sign * float(sent_rad)
        res = self.controller.solve(
            route=self.route,
            station_m=ctrl_station,
            ey_m=ctrl_ey,
            heading_rad=ctrl_heading,
            speed_mps=old_vx,
            wheel_rad=ctrl_wheel,
            prev_cmd_rad=prev_phys_rad,
        )
        self._cmd_history.append(res.steering_rad)
        raw_steering_rad = self.steering_sign * res.steering_rad
        return (
            dict(
                status,
                reason='tracking',
                physical_target_deg=res.steering_deg,
                requested_delta_deg=res.delta_steering_deg,
                feedforward_deg=res.feedforward_deg,
                raw_steering_rad=float(raw_steering_rad),
                speed_gate_mps=0.15,
                solve_time_ms=res.solve_time_ms,
                admm_iters=res.admm_iters,
                primal_residual=res.primal_residual,
            ),
            delayed_odom,
        )
