"""Preview errors with the existing PID projection convention (beta=0)."""

from bisect import bisect_left
import math

from .path_utils import Waypoint, cumulative_lengths, curvature_at, normalize_angle, recompute_yaws, remove_near_duplicates


class PreviewErrorTracker:
    def __init__(self, points):
        self.points = remove_near_duplicates([Waypoint(p.x, p.y, p.yaw) for p in points], 1e-6)
        if len(self.points) < 2:
            raise ValueError("path collapsed to one point")
        recompute_yaws(self.points)
        self.s = cumulative_lengths(self.points)
        self.curvature = [curvature_at(self.points, i) for i in range(len(self.points))]
        self.index = None

    def update(self, x, y, yaw, preview_distance, ahead=120, back=5):
        if not all(math.isfinite(v) for v in (x, y, yaw, preview_distance)):
            raise ValueError('non-finite tracking error input')
        px = x + preview_distance * math.cos(yaw)
        py = y + preview_distance * math.sin(yaw)
        best = fallback = None
        start = 0 if self.index is None else max(0, self.index-back)
        stop = len(self.points)-1 if self.index is None else min(len(self.points)-1, self.index+ahead)
        for i in range(start, stop):
            a, b = self.points[i:i+2]
            dx, dy = b.x-a.x, b.y-a.y
            length2 = dx*dx + dy*dy
            t = 0.0 if length2 <= 1e-12 else min(1., max(0., ((px-a.x)*dx+(py-a.y)*dy)/length2))
            rx, ry = a.x+t*dx, a.y+t*dy
            heading = math.atan2(dy, dx) if length2 > 1e-12 else a.yaw
            difference = abs(normalize_angle(yaw-heading))
            score = (rx-px)**2 + (ry-py)**2 + (0.5*difference)**2
            candidate = (score, i, t, rx, ry, heading)
            if fallback is None or score < fallback[0]:
                fallback = candidate
            if difference <= math.pi/2 and (best is None or score < best[0]):
                best = candidate
        choice = best if best is not None else fallback
        if choice is None:
            raise ValueError('no preview projection segment')
        _, i, t, rx, ry, heading = choice
        projected_s = (1-t)*self.s[i] + t*self.s[i+1]
        self.index = min(max(bisect_left(self.s, projected_s), i), len(self.points)-1)
        return dict(
            heading_error_rad=normalize_angle(yaw-heading),
            preview_error_m=-(px-rx)*math.sin(heading)+(py-ry)*math.cos(heading),
            reference_curvature_per_m=(1-t)*self.curvature[i]+t*self.curvature[i+1],
            preview_x_m=px, preview_y_m=py, reference_x_m=rx, reference_y_m=ry,
            reference_yaw_rad=heading,
        )
