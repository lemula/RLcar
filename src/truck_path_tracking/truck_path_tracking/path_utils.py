"""Geometry and YAML path helpers shared by the tracking nodes."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Iterable

import yaml


@dataclass
class Waypoint:
    x: float
    y: float
    yaw: float = 0.0
    speed: float | None = None


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def quaternion_from_yaw(yaw: float) -> tuple[float, float, float, float]:
    return 0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)


def _as_waypoint(item) -> Waypoint:
    if isinstance(item, dict):
        if "pose" in item:
            pose = item["pose"]
            position = pose.get("position", pose)
            return Waypoint(
                x=float(position["x"]),
                y=float(position["y"]),
                yaw=float(item.get("yaw", pose.get("yaw", 0.0))),
                speed=_optional_float(item.get("speed", item.get("velocity"))),
            )
        if "position" in item:
            position = item["position"]
            return Waypoint(
                x=float(position["x"]),
                y=float(position["y"]),
                yaw=float(item.get("yaw", 0.0)),
                speed=_optional_float(item.get("speed", item.get("velocity"))),
            )
        return Waypoint(
            x=float(item["x"]),
            y=float(item["y"]),
            yaw=float(item.get("yaw", 0.0)),
            speed=_optional_float(item.get("speed", item.get("velocity"))),
        )
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        yaw = float(item[2]) if len(item) >= 3 else 0.0
        speed = float(item[3]) if len(item) >= 4 else None
        return Waypoint(float(item[0]), float(item[1]), yaw, speed)
    raise ValueError(f"Unsupported waypoint entry: {item!r}")


def _optional_float(value) -> float | None:
    return None if value is None else float(value)


def resolve_path_file(path_file: str, package_name: str) -> str:
    """Resolve a launch argument to an explicit file or an installed route."""
    source = Path(path_file).expanduser()
    if os.path.dirname(path_file) or source.is_file():
        return str(source)

    from ament_index_python.packages import get_package_share_directory

    return str(Path(get_package_share_directory(package_name)) / "path" / source)


def load_path(
    path_file: str, *, local_frame: str | None = None
) -> tuple[str, list[Waypoint]]:
    """Load waypoints and, for site templates, align their start to the local origin."""
    source = Path(path_file).expanduser()
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    frame_id = "mocap_world"
    entries = data
    if isinstance(data, dict):
        frame_id = str(data.get("frame_id", frame_id))
        entries = data.get("waypoints", data.get("path", data.get("poses")))
    if entries is None:
        raise ValueError("Path YAML has no waypoints/path/poses field")
    points = [_as_waypoint(item) for item in entries]
    if len(points) < 2:
        raise ValueError("At least two waypoints are required")
    if local_frame is not None and isinstance(data, dict) and "local_origin" not in data:
        site_template = (
            frame_id == "test_area" and data.get("reference_point") == "rear_axle_center"
        )
        if site_template or data.get("path_type") == "start_relative":
            start = points[0]
            cosine, sine = math.cos(start.yaw), math.sin(start.yaw)
            aligned = []
            for point in points:
                dx, dy = point.x - start.x, point.y - start.y
                aligned.append(Waypoint(
                    cosine * dx + sine * dy,
                    -sine * dx + cosine * dy,
                    normalize_angle(point.yaw - start.yaw),
                    point.speed,
                ))
            return local_frame, aligned
    return frame_id, points


def cumulative_lengths(points: list[Waypoint]) -> list[float]:
    result = [0.0]
    for first, second in zip(points, points[1:]):
        result.append(
            result[-1] + math.hypot(second.x - first.x, second.y - first.y)
        )
    return result


def recompute_yaws(points: list[Waypoint]) -> None:
    for index in range(len(points) - 1):
        dx = points[index + 1].x - points[index].x
        dy = points[index + 1].y - points[index].y
        if math.hypot(dx, dy) > 1.0e-9:
            points[index].yaw = math.atan2(dy, dx)
    if len(points) >= 2:
        points[-1].yaw = points[-2].yaw


def remove_near_duplicates(
    points: Iterable[Waypoint], minimum_distance: float
) -> list[Waypoint]:
    filtered: list[Waypoint] = []
    for point in points:
        if not filtered:
            filtered.append(point)
            continue
        distance = math.hypot(
            point.x - filtered[-1].x,
            point.y - filtered[-1].y,
        )
        if distance >= minimum_distance:
            filtered.append(point)
    return filtered


def interpolate_at_s(
    points: list[Waypoint], cumulative: list[float], distance_s: float
) -> Waypoint:
    distance_s = clamp(distance_s, 0.0, cumulative[-1])
    index = max(
        0,
        min(len(points) - 2, bisect_right(cumulative, distance_s) - 1),
    )
    segment_length = cumulative[index + 1] - cumulative[index]
    ratio = 0.0 if segment_length < 1.0e-9 else (
        distance_s - cumulative[index]
    ) / segment_length
    first = points[index]
    second = points[index + 1]
    speed = first.speed
    if first.speed is not None and second.speed is not None:
        speed = (
            first.speed + ratio * (second.speed - first.speed)
        )
    yaw_delta = normalize_angle(second.yaw - first.yaw)
    return Waypoint(
        x=first.x + ratio * (second.x - first.x),
        y=first.y + ratio * (second.y - first.y),
        yaw=normalize_angle(first.yaw + ratio * yaw_delta),
        speed=speed,
    )


def resample_path(points: list[Waypoint], spacing: float) -> list[Waypoint]:
    if len(points) < 2:
        return list(points)
    cumulative = cumulative_lengths(points)
    total = cumulative[-1]
    if total < 1.0e-9:
        return [points[0]]
    samples = []
    distance_s = 0.0
    while distance_s < total:
        samples.append(interpolate_at_s(points, cumulative, distance_s))
        distance_s += spacing
    samples.append(interpolate_at_s(points, cumulative, total))
    recompute_yaws(samples)
    return samples


def curvature_at(points: list[Waypoint], index: int) -> float:
    if len(points) < 3:
        return 0.0
    index = max(1, min(len(points) - 2, index))
    first = points[index - 1]
    middle = points[index]
    last = points[index + 1]
    a = math.hypot(middle.x - first.x, middle.y - first.y)
    b = math.hypot(last.x - middle.x, last.y - middle.y)
    c = math.hypot(last.x - first.x, last.y - first.y)
    denominator = a * b * c
    if denominator < 1.0e-9:
        return 0.0
    cross = (
        (middle.x - first.x) * (last.y - first.y)
        - (middle.y - first.y) * (last.x - first.x)
    )
    return 2.0 * cross / denominator
