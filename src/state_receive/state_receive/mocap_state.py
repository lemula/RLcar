"""Validate LuMo frames and convert rigid-body state to rear-axle state."""

from collections import deque
from dataclasses import dataclass
import math


def normalize_quaternion(q):
    if len(q) != 4 or not all(math.isfinite(v) for v in q):
        raise ValueError("invalid quaternion")
    norm = math.sqrt(sum(v * v for v in q))
    if norm < 1.0e-6:
        raise ValueError("zero quaternion")
    return tuple(v / norm for v in q)


def multiply_quaternions(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return normalize_quaternion((
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ))


def rotate_vector(q, v):
    x, y, z, w = normalize_quaternion(q)
    vx, vy, vz = v
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + y * tz - z * ty,
        vy + w * ty + z * tx - x * tz,
        vz + w * tz + x * ty - y * tx,
    )


def quaternion_yaw(q):
    x, y, z, w = q
    return math.atan2(2.0 * (w * z + x * y),
                      1.0 - 2.0 * (y * y + z * z))


@dataclass(frozen=True)
class MocapConfig:
    position_scale: float = 0.001
    rear_axle_in_rigid_m: tuple = (-0.7, 0.0, 0.0)
    world_from_mocap_quaternion: tuple = (0.0, 0.0, 0.0, 1.0)
    vehicle_in_rigid_quaternion: tuple = (0.0, 0.0, 0.0, 1.0)
    rigid_body_id: int = -1
    rigid_body_name: str = ""
    velocity_window: float = 0.15
    velocity_min_duration: float = 0.05
    max_sample_gap: float = 0.25
    max_abs_speed: float = 3.0
    max_position_step: float = 0.3
    source_timestamp_field: str = "TimeStamp"
    source_timestamp_scale: float = 0.0
    source_timestamp_is_unix: bool = False
    max_source_age: float = 0.20

    def __post_init__(self):
        if self.source_timestamp_field not in (
                "TimeStamp", "uCameraSyncTime", "uBroadcastTime"):
            raise ValueError("unsupported source_timestamp_field")
        positive = (self.position_scale, self.velocity_window,
                    self.velocity_min_duration, self.max_sample_gap,
                    self.max_abs_speed, self.max_position_step,
                    self.max_source_age)
        if not all(math.isfinite(v) and v > 0 for v in positive):
            raise ValueError("scales, windows and bounds must be positive")
        if self.velocity_min_duration > self.velocity_window:
            raise ValueError("velocity_min_duration exceeds velocity_window")
        if self.source_timestamp_scale < 0 or not math.isfinite(
                self.source_timestamp_scale):
            raise ValueError("invalid source_timestamp_scale")
        if self.source_timestamp_is_unix and not self.source_timestamp_scale:
            raise ValueError("Unix timestamp mode requires a timestamp scale")
        if len(self.rear_axle_in_rigid_m) != 3 or not all(
                math.isfinite(v) for v in self.rear_axle_in_rigid_m):
            raise ValueError("invalid rear-axle offset")
        normalize_quaternion(self.world_from_mocap_quaternion)
        normalize_quaternion(self.vehicle_in_rigid_quaternion)


@dataclass(frozen=True)
class VehicleState:
    frame_id: int
    source_timestamp: int
    rigid_body_id: int
    rigid_body_name: str
    quality_grade: int
    rigid_position: tuple
    rigid_orientation: tuple
    position: tuple
    yaw: float
    longitudinal_speed: float
    lateral_speed: float
    yaw_rate: float
    velocity_ready: bool


class MocapStateProcessor:
    """Accept new tracked frames only; estimate rear-axle velocity by regression.

    Select the per-frame timestamp explicitly. The legacy TimeStamp counter
    can be coarse and need not advance on each camera frame. The deployed
    YAML uses uCameraSyncTime in microseconds; the default preserves legacy
    caller behavior. Absolute age checks require synchronized Unix clocks.
    No missing/frozen timestamp fallback or cached state refresh is used.
    """

    def __init__(self, config):
        self.config = config
        self.selected_id = None
        self.last_frame_id = None
        self.last_source_timestamp = None
        self.source_time_origin = None
        self.last_receive_time = None
        self.samples = deque(maxlen=1024)

    def invalidate(self):
        self.samples.clear()

    def _select_rigid(self, frame):
        matches = list(frame.rigidBodys)
        if self.config.rigid_body_id >= 0:
            matches = [r for r in matches
                       if r.Id == self.config.rigid_body_id]
        if self.config.rigid_body_name:
            matches = [r for r in matches
                       if r.Name == self.config.rigid_body_name]
        if self.selected_id is not None:
            matches = [r for r in matches if r.Id == self.selected_id]
        if len(matches) != 1:
            raise ValueError("rigid body missing or ambiguous; set ID/name")
        rigid = matches[0]
        if not rigid.IsTrack:
            raise ValueError("selected rigid body is not tracked")
        self.selected_id = int(rigid.Id)
        return rigid

    def process(self, frame, receive_time, wall_time=None):
        try:
            return self._process(frame, receive_time, wall_time)
        except (ValueError, ArithmeticError):
            self.invalidate()
            raise

    def _process(self, frame, receive_time, wall_time):
        cfg = self.config
        if not math.isfinite(receive_time):
            raise ValueError("invalid receive time")
        frame_id = int(frame.FrameId)
        timestamp = getattr(frame, cfg.source_timestamp_field, None)
        if timestamp is None:
            raise ValueError("configured source timestamp field is missing")
        source_time = int(timestamp)
        if cfg.source_timestamp_field != "TimeStamp" and source_time <= 0:
            raise ValueError("selected source timestamp is missing or zero")
        if self.last_frame_id is not None:
            difference = (frame_id - self.last_frame_id) % (2 ** 32)
            if difference == 0 or difference >= 2 ** 31:
                raise ValueError("duplicate or out-of-order frame ID")
        if self.last_source_timestamp is not None:
            if source_time <= self.last_source_timestamp:
                raise ValueError("source timestamp is not advancing")
        if cfg.source_timestamp_is_unix:
            if not source_time or wall_time is None:
                raise ValueError("missing synchronized timestamp")
            age = wall_time - source_time * cfg.source_timestamp_scale
            if not -0.05 <= age <= cfg.max_source_age:
                raise ValueError("source timestamp is stale or in the future")
        if self.last_receive_time is not None:
            gap = receive_time - self.last_receive_time
            if gap <= 0:
                raise ValueError("receive time is not advancing")
            if gap > cfg.max_sample_gap:
                self.invalidate()
        self.last_frame_id = frame_id
        self.last_source_timestamp = source_time
        self.last_receive_time = receive_time
        rigid = self._select_rigid(frame)
        p = (rigid.X, rigid.Y, rigid.Z)
        if not all(math.isfinite(v) for v in p):
            raise ValueError("position contains non-finite values")
        q = normalize_quaternion((rigid.qx, rigid.qy, rigid.qz, rigid.qw))
        rigid_position = rotate_vector(
            cfg.world_from_mocap_quaternion,
            tuple(v * cfg.position_scale for v in p),
        )
        rigid_orientation = multiply_quaternions(
            cfg.world_from_mocap_quaternion, q)
        offset = rotate_vector(rigid_orientation, cfg.rear_axle_in_rigid_m)
        position = tuple(a + b for a, b in zip(rigid_position, offset))
        orientation = multiply_quaternions(
            rigid_orientation, cfg.vehicle_in_rigid_quaternion)
        yaw = quaternion_yaw(orientation)
        if cfg.source_timestamp_scale:
            if not source_time:
                raise ValueError("source timestamp required for time scaling")
            if self.source_time_origin is None:
                self.source_time_origin = source_time
            sample_time = (source_time - self.source_time_origin) * (
                cfg.source_timestamp_scale)
        else:
            sample_time = receive_time
        unwrapped_yaw = yaw
        if self.samples:
            previous = self.samples[-1]
            if sample_time <= previous[0]:
                raise ValueError("sample timestamp is not advancing")
            step = math.dist(position, previous[1:4])
            if step > cfg.max_position_step:
                raise ValueError("position jump exceeds limit")
            unwrapped_yaw = previous[4] + math.atan2(
                math.sin(yaw - previous[4]), math.cos(yaw - previous[4]))
        self.samples.append((sample_time, *position, unwrapped_yaw))
        while len(self.samples) > 2 and (
                sample_time - self.samples[0][0] > cfg.velocity_window):
            self.samples.popleft()
        ready = len(self.samples) >= 3 and (
            sample_time - self.samples[0][0] >= cfg.velocity_min_duration)
        vx = vy = yaw_rate = 0.0
        if ready:
            times = [s[0] - self.samples[0][0] for s in self.samples]
            mean_t = sum(times) / len(times)
            denominator = sum((t - mean_t) ** 2 for t in times)

            def slope(index):
                mean_v = sum(s[index] for s in self.samples) / len(times)
                return sum((t - mean_t) * (s[index] - mean_v)
                           for t, s in zip(times, self.samples)) / denominator

            vx, vy, yaw_rate = slope(1), slope(2), slope(4)
            if math.hypot(vx, vy) > cfg.max_abs_speed:
                raise ValueError("estimated speed exceeds limit")
        return VehicleState(
            frame_id, source_time, int(rigid.Id), rigid.Name,
            int(rigid.QualityGrade), rigid_position, rigid_orientation,
            position, yaw,
            vx * math.cos(yaw) + vy * math.sin(yaw),
            -vx * math.sin(yaw) + vy * math.cos(yaw), yaw_rate, ready,
        )
