"""Adapt the RLcar local rear-axle template to diagnostic model inputs."""
from collections import deque
import math
from pathlib import Path

import numpy as np
import yaml

from .protocol import DT, PREVIEW_S, WINDOW, steering_command, wrap

TEST_PATHS = Path('/home/orin24/RLcar/src/eth/test_paths')
ROUTES = ('1lane.yaml', '2u.yaml', '38.yaml', '4s.yaml', '5right.yaml', '6tanh.yaml')


class Template:
    """One traversal relative to the initial rear-axle pose, without scaling."""

    def __init__(self, path):
        self.file = TEST_PATHS / path if str(path) in ROUTES else Path(path)
        data = yaml.safe_load(self.file.read_text(encoding='utf8'))
        frame = data.get('frame_id')
        site = frame == 'test_area' and data.get('reference_point') == 'rear_axle_center'
        camera = frame == 'camera_init' and self.file.name == '4s.yaml'
        local = frame == 'tracking_local' and data.get('path_type') == 'local_template'
        if 'local_origin' in data or not (site or camera or local):
            raise ValueError('Unsupported route or recorded origin')
        rows = data['waypoints']
        points = np.array([[p['x'], p['y'], p['yaw']] for p in rows], float)
        if len(points) < 3 or not np.isfinite(points).all():
            raise ValueError('Invalid template')
        if site or camera:
            x, y, a = points[0].copy()
            c, s = math.cos(a), math.sin(a)
            points[:, :2] = (points[:, :2] - [x, y]) @ np.array([[c, -s], [s, c]])
            points[:, 2] -= a
        self.closed = bool(data.get('closed', False))
        self.station = 0.
        self.speed = float(data.get('nominal_speed_mps', .15))
        self.xy = points[:, :2]
        self.vec = np.diff(self.xy, axis=0)
        self.length = np.linalg.norm(self.vec, axis=1)
        if np.min(self.length) < 1e-6:
            raise ValueError('Repeated waypoints')
        self.s = np.r_[0., np.cumsum(self.length)]
        self.yaw = np.unwrap(points[:, 2])
        if site:
            self.s = np.array([p['s'] for p in rows], float)
            self.curvature = np.array([p['curvature'] for p in rows], float)
            if (self.s[0] != 0 or not np.all(np.diff(self.s) > 0)
                    or not np.allclose(np.diff(self.s), self.length, atol=1e-4)
                    or not np.isfinite(self.curvature).all()):
                raise ValueError('Invalid arc length or curvature')
        else:
            self.curvature = np.gradient(self.yaw, self.s, edge_order=2)
        if self.closed and (np.linalg.norm(self.xy[-1]-self.xy[0]) > 1e-4
                            or abs(wrap(self.yaw[-1]-self.yaw[0])) > 1e-4):
            raise ValueError('Closed route has a discontinuous seam')

    def measure(self, x, y, yaw, vx):
        offset = np.array([x, y]) - self.xy[:-1]
        t = np.clip(np.sum(offset * self.vec, axis=1) / self.length**2, 0., 1.)
        diff = offset - self.vec * t[:, None]
        dist2 = np.sum(diff**2, axis=1)
        if self.closed:
            # Keep the two crossings and both coincident ends on separate branches.
            near = ((self.s[1:] >= self.station - .35)
                    & (self.s[:-1] <= self.station + .65))
            dist2[~near] = np.inf
        i = np.argmin(dist2)
        station = float(self.s[i] + t[i] * (self.s[i+1]-self.s[i]))
        self.station = station
        angle = float(np.interp(station, self.s, self.yaw))
        ey = float(-math.sin(angle)*diff[i, 0] + math.cos(angle)*diff[i, 1])
        preview = np.interp(station + max(vx, 0.)*np.asarray(PREVIEW_S), self.s, self.curvature)
        return station, ey, wrap(yaw - angle), preview


class Shadow:
    def __init__(self, path, student):
        self.path = path
        self.student = student
        self.reset()

    def reset(self):
        self.history = deque(maxlen=WINDOW)
        self.last = None
        self.virtual_deg = 0.

    def observe(self, stamp_ns, x, y, yaw, vx, vy, yaw_rate, feedback_rad, *,
                moving_only=True, use_error_rates=True):
        if not all(map(math.isfinite, (x, y, yaw, vx, vy, yaw_rate, feedback_rad))):
            raise ValueError('nonfinite input')
        if stamp_ns <= 0 or vx < (0.15 if moving_only else -.05) or abs(feedback_rad) > math.radians(35):
            raise ValueError('invalid stamp, low/reverse speed or invalid feedback')
        station, ey, psi, preview = self.path.measure(x, y, yaw, vx)
        dy = dpsi = 0.
        if self.last is not None:
            stamp, last_ey, last_psi = self.last
            dt = (stamp_ns - stamp) * 1e-9
            if use_error_rates:
                if not 0.5 * DT <= dt <= 1.5 * DT:
                    raise ValueError('odometry cadence outside shadow window')
                dy = (ey - last_ey) / dt
                dpsi = wrap(psi - last_psi) / dt
            elif not 0 < dt <= .15:
                raise ValueError(f'eth_1214 odometry source gap {dt:.3f} s')
        # Rear-axle sideslip proxy; not calibrated as the CarSim CG measurement.
        beta = math.atan2(vy, vx) if vx >= .05 else 0.
        raw = np.array([ey, dy, psi, dpsi, beta, yaw_rate, max(0., vx),
                        math.degrees(feedback_rad), self.virtual_deg, *preview], np.float32)
        self.last = (stamp_ns, ey, psi)
        return station, raw

    def infer(self, raw):
        self.history.extend([raw] * (1 if self.history else WINDOW))
        return self.student.predict(np.stack(self.history))

    def step(self, stamp_ns, x, y, yaw, vx, vy, yaw_rate, feedback_rad):
        station, raw = self.observe(stamp_ns, x, y, yaw, vx, vy, yaw_rate, feedback_rad)
        requested = self.infer(raw)
        self.virtual_deg, applied = steering_command(self.virtual_deg, requested)
        return dict(stamp_ns=stamp_ns, station_m=station, raw=raw.tolist(),
                    path_file=self.path.file.name, remaining_m=float(self.path.s[-1]-station),
                    requested_delta_deg=requested, virtual_delta_deg=applied,
                    virtual_steering_deg=self.virtual_deg)
