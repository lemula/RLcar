"""ETH v2 physical sensor frame and receiver history (50 ms, 16 x 14)."""

from collections import deque
import math

import numpy as np


PROTOCOL = 'eth-v2-student-16x14'
PERIOD = 0.05
WINDOW = 16
PREVIEW_TIMES = (0., .25, .5, .75, 1.)
FEATURES = (
    'ey_m', 'ey_rate_mps', 'heading_rad', 'heading_rate_radps', 'beta_rad',
    'yaw_rate_radps', 'speed_mps', 'wheel_feedback_deg', 'previous_sent_deg',
    *(f'curvature_{int(t * 1000)}ms_inv_m' for t in PREVIEW_TIMES),
)
SENSOR_FEATURES = FEATURES[:8] + FEATURES[9:]
SCALES = tuple(np.array([
    1., 2., math.radians(10), math.radians(30), math.radians(5),
    math.radians(30), 10., 30., 30., *([.05] * len(PREVIEW_TIMES)),
], dtype=np.float32).tolist())


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


class SensorFrameEncoder:
    """Port of the supplied training PathProjection and measurement_frame."""

    def __init__(self, path):
        self.xy = np.column_stack((path['x'], path['y']))
        self.s, self.curvature = path['s'], path['curvature']
        self.vec = np.diff(self.xy, axis=0)
        self.norm2 = np.einsum('ij,ij->i', self.vec, self.vec)
        self.yaw = np.arctan2(self.vec[:, 1], self.vec[:, 0])
        self.station = 0.
        self.previous_error = None

    def step(self, x, y, yaw, vx, vy, yaw_rate, wheel_rad):
        if not all(math.isfinite(v) for v in (x, y, yaw, vx, vy, yaw_rate, wheel_rad)):
            raise ValueError('non-finite ETH v2 sensor sample')
        lo = max(0, int(np.searchsorted(self.s, self.station - 2.)) - 1)
        hi = min(len(self.vec), int(np.searchsorted(self.s, self.station + 5., side='right')))
        nearby = slice(lo, hi)
        xy = np.array([x, y])
        ratio = np.clip(np.einsum('ij,ij->i', xy - self.xy[nearby], self.vec[nearby])
                        / np.maximum(self.norm2[nearby], 1e-12), 0., 1.)
        diff = xy - (self.xy[nearby] + ratio[:, None] * self.vec[nearby])
        heading = wrap(yaw - self.yaw[nearby])
        score = np.einsum('ij,ij->i', diff, diff) + (6. * heading)**2
        i = int(score.argmin())
        j = lo + i
        self.station = float(self.s[j] + ratio[i] * (self.s[j + 1] - self.s[j]))
        ey = float(-math.sin(self.yaw[j]) * diff[i, 0] + math.cos(self.yaw[j]) * diff[i, 1])
        psi = float(heading[i])
        ey_rate, psi_rate = (0., 0.) if self.previous_error is None else (
            (ey - self.previous_error[0]) / PERIOD, wrap(psi - self.previous_error[1]) / PERIOD)
        self.previous_error = ey, psi
        curvature = np.interp(
            self.station + max(0., vx) * np.asarray(PREVIEW_TIMES), self.s, self.curvature)
        return np.asarray([
            ey, ey_rate, psi, psi_rate, math.atan2(vy, max(abs(vx), .1)),
            yaw_rate, vx, math.degrees(wheel_rad), *curvature,
        ], dtype=np.float32)


class StudentHistory:
    def __init__(self):
        self.frames = deque(maxlen=WINDOW)
        self.scales = np.asarray(SCALES, dtype=np.float32)

    def reset(self):
        self.frames.clear()

    def step(self, packet, previous_sent_deg):
        if packet.shape != (len(SENSOR_FEATURES),):
            raise ValueError('invalid ETH v2 sensor packet width')
        frame = np.insert(packet, 8, previous_sent_deg).astype(np.float32) / self.scales
        if not np.isfinite(frame).all():
            raise ValueError('non-finite ETH v2 observation')
        if self.frames:
            self.frames.append(frame)
        else:
            self.frames.extend([frame] * WINDOW)
        return np.concatenate(self.frames)
