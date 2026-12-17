"""Runtime-selectable base controllers (MPC, Pure Pursuit, PID) for ETH V3 gated fusion.

All base controllers return physical front-wheel steering angles in DEGREES
using the left-turn-positive convention (matching ETH V3 / hybrid.py).
The ROS boundary applies steering_sign (-1.0 on RLcar) when publishing /tracking/raw_steering_angle.
"""
from dataclasses import dataclass
import math

import numpy as np

from .route import Route, wrap

LIMIT = math.degrees(0.4)
BASE_CONTROLLERS = ('mpc', 'pure_pursuit', 'pid')
BASE_CONTROLLER_ALIASES = {
    'mpc': 'mpc',
    'pure_pursuit': 'pure_pursuit',
    'pure-pursuit': 'pure_pursuit',
    'pp': 'pure_pursuit',
    'pid': 'pid',
}


def resolve_base_controller_name(name: str) -> str:
    key = str(name).strip().lower()
    if key not in BASE_CONTROLLER_ALIASES:
        valid = ', '.join(BASE_CONTROLLERS)
        raise ValueError(f'Unknown base_controller={name!r}; expected one of: {valid} (alias: pp)')
    return BASE_CONTROLLER_ALIASES[key]


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class BaseState:
    """Single delayed physical state frame shared by ETH and the selected base controller."""

    station_m: float
    x: float
    y: float
    yaw: float
    ey_m: float
    heading_rad: float
    vx: float
    vy: float
    yaw_rate: float
    wheel_deg: float
    base_features: np.ndarray
    guided_s: np.ndarray
    guided_d: np.ndarray
    guided_phi: np.ndarray


@dataclass(frozen=True)
class PurePursuitConfig:
    wheelbase: float = 0.51
    lookahead_base: float = 0.8
    lookahead_gain: float = 1.0
    min_lookahead: float = 0.8
    max_lookahead: float = 1.6
    max_steering_deg: float = LIMIT
    use_guided_path: bool = False

    def validate(self) -> None:
        vals = (
            self.wheelbase,
            self.lookahead_base,
            self.lookahead_gain,
            self.min_lookahead,
            self.max_lookahead,
            self.max_steering_deg,
        )
        if not all(math.isfinite(v) for v in vals):
            raise ValueError('PurePursuitConfig parameters must be finite')
        if self.wheelbase <= 0.0:
            raise ValueError('wheelbase must be positive')
        if self.min_lookahead <= 0.0 or self.min_lookahead > self.max_lookahead:
            raise ValueError('invalid Pure Pursuit lookahead bounds')
        if self.max_steering_deg <= 0.0:
            raise ValueError('pp_max_steering_deg must be positive')


@dataclass(frozen=True)
class PidConfig:
    preview_distance: float = 0.5
    wheelbase: float = 0.51
    kp_preview: float = 20.0
    ki_preview: float = 0.0
    kd_preview: float = 0.0
    kp_yaw: float = 0.5
    ki_yaw: float = 0.0
    kd_yaw: float = 0.0
    kff_curvature: float = 0.0
    integral_limit: float = 8.0
    steer_limit_deg: float = 20.0
    matching_heading_weight: float = 0.5
    dt: float = 0.05

    def validate(self) -> None:
        vals = (
            self.preview_distance,
            self.wheelbase,
            self.kp_preview,
            self.ki_preview,
            self.kd_preview,
            self.kp_yaw,
            self.ki_yaw,
            self.kd_yaw,
            self.kff_curvature,
            self.integral_limit,
            self.steer_limit_deg,
            self.matching_heading_weight,
            self.dt,
        )
        if not all(math.isfinite(v) for v in vals):
            raise ValueError('PidConfig parameters must be finite')
        if self.preview_distance < 0.0 or self.wheelbase <= 0.0 or self.steer_limit_deg <= 0.0 or self.dt <= 0.0:
            raise ValueError('invalid PID geometry/limit/dt parameters')


class BaseController:
    name: str = 'base'

    def reset(self) -> None:
        pass

    def compute_raw_deg(self, state: BaseState, route: Route) -> float:
        raise NotImplementedError


class MpcBaseController(BaseController):
    """V3 first-move constrained linear MPC using the pre-solved 2x41 gain matrix."""

    name = 'mpc'

    def __init__(self, mpc_gains: np.ndarray):
        arr = np.asarray(mpc_gains, dtype=np.float32)
        if arr.shape != (2, 41) or not np.isfinite(arr).all():
            raise ValueError(f'Invalid MPC gain shape: {arr.shape}')
        self.mpc_gains = arr

    def compute_raw_deg(self, state: BaseState, route: Route) -> float:
        both = state.base_features @ self.mpc_gains.T
        mpc_norm = float(both[1] if state.base_features[37] > 0.0 else both[0])
        return mpc_norm * LIMIT


class PurePursuitBaseController(BaseController):
    """Geometric Pure Pursuit base controller (left-turn positive, degrees)."""

    name = 'pure_pursuit'

    def __init__(self, config: PurePursuitConfig = None):
        self.config = config or PurePursuitConfig()
        self.config.validate()

    def compute_raw_deg(self, state: BaseState, route: Route) -> float:
        cfg = self.config
        speed = abs(float(state.vx))
        lookahead = _clamp(
            cfg.lookahead_base + cfg.lookahead_gain * speed,
            cfg.min_lookahead,
            cfg.max_lookahead,
        )
        target_s = min(float(route.s[-1]), float(state.station_m) + lookahead)
        tx, ty, tyaw = route.interpolate_xy_yaw(target_s)
        if cfg.use_guided_path:
            d_offset = float(np.interp(target_s, state.guided_s, state.guided_d))
            tx -= math.sin(tyaw) * d_offset
            ty += math.cos(tyaw) * d_offset
        dx = tx - state.x
        dy = ty - state.y
        actual_lookahead = max(0.05, math.hypot(dx, dy))
        alpha = wrap(math.atan2(dy, dx) - state.yaw)
        steer_rad = math.atan2(2.0 * cfg.wheelbase * math.sin(alpha), actual_lookahead)
        steer_deg = math.degrees(steer_rad)
        return _clamp(steer_deg, -cfg.max_steering_deg, cfg.max_steering_deg)


class PidBaseController(BaseController):
    """Dual-error preview PID base controller matching py_car_pid_tracking (left-turn positive, degrees)."""

    name = 'pid'

    def __init__(self, config: PidConfig = None):
        self.config = config or PidConfig()
        self.config.validate()
        self.reset()

    def reset(self) -> None:
        self._int_preview = 0.0
        self._int_yaw = 0.0
        self._prev_preview = None
        self._prev_yaw_deg = None

    def compute_raw_deg(self, state: BaseState, route: Route) -> float:
        cfg = self.config
        px = state.x + cfg.preview_distance * math.cos(state.yaw)
        py = state.y + cfg.preview_distance * math.sin(state.yaw)
        _, e_preview, e_heading_rad, _, curv = route.project_point(
            px,
            py,
            state.yaw,
            anchor_station=state.station_m + cfg.preview_distance,
            heading_weight=cfg.matching_heading_weight,
            back_window_m=0.5,
            ahead_window_m=2.0,
            use_window=route.closed,
        )
        e_heading_deg = math.degrees(e_heading_rad)

        d_preview = 0.0 if self._prev_preview is None else (e_preview - self._prev_preview) / cfg.dt
        d_yaw = 0.0 if self._prev_yaw_deg is None else (e_heading_deg - self._prev_yaw_deg) / cfg.dt
        self._prev_preview = e_preview
        self._prev_yaw_deg = e_heading_deg

        cand_int_p = _clamp(self._int_preview + e_preview * cfg.dt, -cfg.integral_limit, cfg.integral_limit)
        cand_int_y = _clamp(self._int_yaw + e_heading_deg * cfg.dt, -cfg.integral_limit, cfg.integral_limit)

        u_preview = cfg.kp_preview * e_preview + cfg.ki_preview * cand_int_p + cfg.kd_preview * d_preview
        u_yaw = cfg.kp_yaw * e_heading_deg + cfg.ki_yaw * cand_int_y + cfg.kd_yaw * d_yaw
        ff_deg = cfg.kff_curvature * math.degrees(math.atan(cfg.wheelbase * curv))
        raw_deg = -(u_yaw + u_preview) + ff_deg
        clipped_deg = _clamp(raw_deg, -cfg.steer_limit_deg, cfg.steer_limit_deg)

        # Conditional integration (anti-windup matching py_car_pid_tracking)
        if abs(raw_deg) <= cfg.steer_limit_deg:
            self._int_preview = cand_int_p
            self._int_yaw = cand_int_y
        return clipped_deg


def create_base_controller(
    name: str,
    *,
    mpc_gains: np.ndarray = None,
    pp_config: PurePursuitConfig = None,
    pid_config: PidConfig = None,
) -> BaseController:
    resolved = resolve_base_controller_name(name)
    if resolved == 'mpc':
        if mpc_gains is None:
            raise ValueError('mpc_gains is required when base_controller is mpc')
        return MpcBaseController(mpc_gains)
    if resolved == 'pure_pursuit':
        return PurePursuitBaseController(pp_config)
    if resolved == 'pid':
        return PidBaseController(pid_config)
    raise ValueError(f'Unsupported base_controller: {name!r}')
