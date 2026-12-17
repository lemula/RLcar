"""Bind local path geometry and each odometry frame to one startup origin."""

import math
from pathlib import Path

import yaml

from state_receive.local_frame import LocalOrigin
from .path_utils import Waypoint, cumulative_lengths, load_path


def validate_geometry(points):
    if not all(math.isfinite(v) for p in points for v in (p.x,p.y,p.yaw)):
        raise ValueError('path geometry must be finite')
    length=cumulative_lengths(points)[-1]
    if not math.isfinite(length) or length < 1e-6:
        raise ValueError('path length must be finite and nonzero')


class TrackingSession:
    def __init__(self, path_file, local=False, local_frame='tracking_local'):
        self.local = bool(local)
        self.local_frame = local_frame
        self.path_file = str(path_file)
        frame, points = load_path(path_file, local_frame=local_frame if self.local else None)
        if not frame or not all(math.isfinite(v) for p in points for v in (p.x, p.y, p.yaw)):
            raise ValueError('path frame and finite coordinates are required')
        if any(p.speed is not None and (not math.isfinite(p.speed) or p.speed < 0) for p in points):
            raise ValueError('path speeds must be finite and nonnegative')
        validate_geometry(points)
        document = yaml.safe_load(Path(path_file).read_text(encoding='utf-8'))
        self.closed = isinstance(document, dict) and document.get("closed") is True
        self.saved_origin = None
        if isinstance(document, dict) and 'local_origin' in document:
            self.saved_origin = LocalOrigin.from_dict(document['local_origin'])
            if frame not in (self.saved_origin.local_frame, self.saved_origin.session_frame):
                raise ValueError('recorded origin/path frame mismatch')
        self.base_frame = self.saved_origin.local_frame if self.saved_origin else frame
        if self.local and self.base_frame != local_frame:
            raise ValueError('local mode requires a local template or a recorded local route')
        if self.saved_origin and not self.local:
            raise ValueError('recorded local route requires local coordinate mode')
        self.source_points = points
        self.points = points
        self.frame = frame
        self.origin = self.pending_origin = None
        self.fault = 'waiting for local origin' if self.local else None

    def bind(self, origin):
        if origin.local_frame != self.local_frame or origin.stamp_ns <= 0:
            raise ValueError('origin does not match configured local frame')
        points = self.source_points
        if self.saved_origin:
            if self.saved_origin.world_frame != origin.world_frame:
                raise ValueError('recorded and current mocap worlds differ')
            points = []
            for point in self.source_points:
                p, yaw = self.saved_origin.to_world((point.x, point.y, 0.), point.yaw)
                p, yaw = origin.to_local(p, yaw)
                points.append(Waypoint(p[0], p[1], yaw, point.speed))
        validate_geometry(points)
        self.origin = self.pending_origin = origin
        self.points, self.frame, self.fault = points, origin.session_frame, None

    def accept_origin(self, metadata):
        """Only the initial binding is automatic; any replacement needs reload."""
        try:
            origin = LocalOrigin.from_dict(metadata)
            if origin.local_frame != self.local_frame or origin.stamp_ns <= 0:
                raise ValueError('origin does not match configured local frame')
            self.pending_origin = origin
            if self.origin is None:
                self.bind(origin)
                return True
            if origin != self.origin:
                self.fault = 'local origin changed; disable tracking and reload path'
            return False
        except (ValueError, TypeError, KeyError):
            self.pending_origin = None
            self.fault = 'invalid local origin metadata'
            raise
