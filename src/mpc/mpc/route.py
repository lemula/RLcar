"""Route loading, start-relative local alignment, and rear-axle projection."""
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
    for base in (TRUCK_PATHS, TEST_PATHS):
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
            raise ValueError('World-bound recorded local paths are not supported as start-relative templates')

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

    def measure(self, x: float, y: float, yaw: float):
        """Project rear-axle pose onto route; returns (station, ey_left_pos, heading_err, ref_yaw, curvature)."""
        offset = np.array([x, y], dtype=float) - self.xy[:-1]
        t = np.clip(np.sum(offset * self.vec, axis=1) / (self.length ** 2), 0.0, 1.0)
        diff = offset - self.vec * t[:, None]
        dist2 = np.sum(diff ** 2, axis=1)
        if self.closed:
            near = (self.s[1:] >= self.station - 0.35) & (self.s[:-1] <= self.station + 0.65)
            if np.any(near):
                dist2 = dist2.copy()
                dist2[~near] = np.inf
        i = int(np.argmin(dist2))
        station = float(self.s[i] + t[i] * (self.s[i + 1] - self.s[i]))
        self.station = station
        ref_yaw = float(np.interp(station, self.s, self.yaw))
        ey = float(-math.sin(ref_yaw) * diff[i, 0] + math.cos(ref_yaw) * diff[i, 1])
        curv = float(np.interp(station, self.s, self.curvature))
        return station, ey, wrap(yaw - ref_yaw), ref_yaw, curv

    def curvature_preview(self, s_query: np.ndarray) -> np.ndarray:
        """Interpolate signed curvature along preview stations (clamped at endpoints)."""
        return np.interp(s_query, self.s, self.curvature)

    def interpolate_xy_yaw(self, target_s: float):
        s_clamped = float(np.clip(target_s, 0.0, self.s[-1]))
        tx = float(np.interp(s_clamped, self.s, self.xy[:, 0]))
        ty = float(np.interp(s_clamped, self.s, self.xy[:, 1]))
        tyaw = float(np.interp(s_clamped, self.s, self.yaw))
        return tx, ty, tyaw
