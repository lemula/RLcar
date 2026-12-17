"""Route loading, start-relative alignment, and rear-axle/preview projection."""
import math
from pathlib import Path

import numpy as np
import yaml

TEST_PATHS = Path('/home/orin24/RLcar/src/eth/test_paths')
TRUCK_PATHS = Path('/home/orin24/RLcar/src/truck_path_tracking/path')
KNOWN_ROUTES = ('1lane.yaml', '2u.yaml', '38.yaml', '4s.yaml', '5right.yaml', '6tanh.yaml')


def wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def resolve_route_path(path_file: str) -> Path:
    candidate = Path(path_file).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    for base in (TEST_PATHS, TRUCK_PATHS):
        p = base / path_file
        if p.is_file():
            return p.resolve()
    raise FileNotFoundError(f'Route file not found: {path_file}')


class Route:
    """Reference trajectory in start-aligned local coordinates (rear-axle reference)."""

    def __init__(self, path_file: str):
        self.file = resolve_route_path(path_file)
        data = yaml.safe_load(self.file.read_text(encoding='utf-8'))
        if not isinstance(data, dict) or 'waypoints' not in data:
            raise ValueError(f'Invalid route YAML structure: {self.file}')
        if 'local_origin' in data:
            raise ValueError('Recorded world-bound local routes are not supported as start-relative templates')

        frame = data.get('frame_id', '')
        site = frame == 'test_area' and data.get('reference_point') == 'rear_axle_center'
        local = frame == 'tracking_local'
        camera = frame == 'camera_init' or data.get('path_type') == 'start_relative'
        if not (site or local or camera):
            raise ValueError(f'Unsupported route frame_id={frame!r} in {self.file}')

        rows = data['waypoints']
        points = np.array([[p['x'], p['y'], p['yaw']] for p in rows], dtype=float)
        if len(points) < 3 or not np.isfinite(points).all():
            raise ValueError('Route requires at least 3 finite waypoints')

        if site or camera:
            x0, y0, a0 = points[0].copy()
            c, s = math.cos(a0), math.sin(a0)
            points[:, :2] = (points[:, :2] - [x0, y0]) @ np.array([[c, -s], [s, c]])
            points[:, 2] -= a0

        self.closed = bool(data.get('closed', False))
        self.station = 0.0
        self.speed = float(data.get('nominal_speed_mps', 0.15))
        self.xy = points[:, :2]
        self.vec = np.diff(self.xy, axis=0)
        self.length = np.linalg.norm(self.vec, axis=1)
        if np.min(self.length) < 1e-6:
            raise ValueError('Repeated consecutive waypoints in route')
        self.s = np.r_[0.0, np.cumsum(self.length)]
        self.yaw = np.unwrap(points[:, 2])

        if site and all('s' in p and 'curvature' in p for p in rows):
            self.s = np.array([p['s'] for p in rows], dtype=float)
            self.curvature = np.array([p['curvature'] for p in rows], dtype=float)
            if (
                self.s[0] != 0.0
                or not np.all(np.diff(self.s) > 0.0)
                or not np.allclose(np.diff(self.s), self.length, atol=1e-4)
                or not np.isfinite(self.curvature).all()
            ):
                raise ValueError('Invalid arc length or curvature in site route')
        else:
            self.curvature = np.gradient(self.yaw, self.s, edge_order=2)

        if self.closed and (
            np.linalg.norm(self.xy[-1] - self.xy[0]) > 1e-4
            or abs(wrap(float(self.yaw[-1] - self.yaw[0]))) > 1e-4
        ):
            raise ValueError('Closed route has a discontinuous seam')

    def reset(self) -> None:
        self.station = 0.0

    def project_point(
        self,
        x: float,
        y: float,
        yaw: float,
        *,
        anchor_station: float = None,
        heading_weight: float = 0.0,
        back_window_m: float = 0.35,
        ahead_window_m: float = 0.65,
        use_window: bool = False,
    ):
        """Project (x, y) onto the polyline; returns (station, ey_left_pos, heading_err, ref_yaw, curvature)."""
        offset = np.array([x, y], dtype=float) - self.xy[:-1]
        t = np.clip(np.sum(offset * self.vec, axis=1) / (self.length ** 2), 0.0, 1.0)
        diff = offset - self.vec * t[:, None]
        score = np.sum(diff ** 2, axis=1)
        if heading_weight > 0.0:
            seg_yaw = np.arctan2(self.vec[:, 1], self.vec[:, 0])
            dpsi = (yaw - seg_yaw + math.pi) % (2.0 * math.pi) - math.pi
            score = score + (heading_weight * dpsi) ** 2
        if use_window and anchor_station is not None:
            near = (self.s[1:] >= anchor_station - back_window_m) & (
                self.s[:-1] <= anchor_station + ahead_window_m
            )
            if np.any(near):
                score = score.copy()
                score[~near] = np.inf
        i = int(np.argmin(score))
        station = float(self.s[i] + t[i] * (self.s[i + 1] - self.s[i]))
        ref_yaw = float(np.interp(station, self.s, self.yaw))
        ey = float(-math.sin(ref_yaw) * diff[i, 0] + math.cos(ref_yaw) * diff[i, 1])
        curv = float(np.interp(station, self.s, self.curvature))
        return station, ey, wrap(yaw - ref_yaw), ref_yaw, curv

    def measure(self, x: float, y: float, yaw: float):
        """Project rear-axle pose and advance route station."""
        station, ey, heading_err, ref_yaw, curv = self.project_point(
            x,
            y,
            yaw,
            anchor_station=self.station,
            heading_weight=0.0,
            back_window_m=0.35,
            ahead_window_m=0.65,
            use_window=self.closed,
        )
        self.station = station
        return station, ey, heading_err, ref_yaw, curv

    def interpolate_xy_yaw(self, target_s: float):
        """Interpolate (x, y, yaw) at arc-length target_s."""
        s_clamped = float(np.clip(target_s, 0.0, self.s[-1]))
        tx = float(np.interp(s_clamped, self.s, self.xy[:, 0]))
        ty = float(np.interp(s_clamped, self.s, self.xy[:, 1]))
        tyaw = float(np.interp(s_clamped, self.s, self.yaw))
        return tx, ty, tyaw
