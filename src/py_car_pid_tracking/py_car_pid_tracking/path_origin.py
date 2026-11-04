"""Preserve a recorded physical route when a later startup uses another origin."""

from pathlib import Path

import yaml

from state_receive.local_frame import LocalOrigin
from truck_path_tracking.path_utils import Waypoint


def recorded_origin(path_file, frame):
    data = yaml.safe_load(Path(path_file).read_text(encoding='utf-8'))
    if not isinstance(data, dict) or 'local_origin' not in data:
        return None
    origin = LocalOrigin.from_dict(data['local_origin'])
    if frame not in (origin.local_frame, origin.session_frame):
        raise ValueError('recorded origin does not match path frame')
    return origin


def rebase_points(points, old, new):
    if old.world_frame != new.world_frame:
        raise ValueError('recorded and current origins use different world frames')
    if old.local_frame != new.local_frame:
        raise ValueError('recorded and current local frames differ')
    result = []
    for point in points:
        position, yaw = old.to_world((point.x, point.y, 0.), point.yaw)
        position, yaw = new.to_local(position, yaw)
        result.append(Waypoint(position[0], position[1], yaw, point.speed))
    return result
