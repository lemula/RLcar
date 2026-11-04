"""A frozen yaw-aligned origin at the vehicle rear axle; SI units throughout."""

from dataclasses import dataclass
import math
import re


def wrap_yaw(value):
    return math.atan2(math.sin(value), math.cos(value))


@dataclass(frozen=True)
class LocalOrigin:
    x: float
    y: float
    z: float
    yaw: float
    world_frame: str = 'mocap_world'
    local_frame: str = 'tracking_local'
    session_id: str = 'unspecified'
    stamp_ns: int = 0

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.x, self.y, self.z, self.yaw)):
            raise ValueError('origin contains non-finite values')
        if (not all(isinstance(v, str) and v.strip() for v in
                    (self.world_frame, self.local_frame, self.session_id))
                or self.world_frame == self.local_frame):
            raise ValueError('origin frames must be distinct and session must be named')
        if isinstance(self.stamp_ns, bool) or not isinstance(self.stamp_ns, int) or self.stamp_ns < 0:
            raise ValueError('origin stamp_ns must be a nonnegative integer')
        if not re.fullmatch(r'[A-Za-z0-9_]{1,64}', self.session_id):
            raise ValueError('invalid origin session identifier')

    @property
    def session_frame(self):
        return f'{self.local_frame}__{self.session_id}'

    def to_local(self, position, yaw):
        if len(position) != 3 or not all(math.isfinite(v) for v in (*position, yaw)):
            raise ValueError('invalid input pose')
        dx, dy = position[0] - self.x, position[1] - self.y
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return ((c * dx + s * dy, -s * dx + c * dy, position[2] - self.z),
                wrap_yaw(yaw - self.yaw))

    def to_world(self, position, yaw):
        if len(position) != 3 or not all(math.isfinite(v) for v in (*position, yaw)):
            raise ValueError('invalid input pose')
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return ((self.x + c * position[0] - s * position[1],
                 self.y + s * position[0] + c * position[1], self.z + position[2]),
                wrap_yaw(yaw + self.yaw))

    def as_dict(self):
        return dict(version=1, world_frame=self.world_frame, local_frame=self.local_frame,
                    session_frame=self.session_frame,
                    session_id=self.session_id, stamp_ns=self.stamp_ns,
                    position=[self.x, self.y, self.z], yaw=self.yaw)

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or data.get('version') != 1:
            raise ValueError('unsupported origin metadata')
        try:
            position = data['position']
            if len(position) != 3:
                raise ValueError('origin position must have three values')
            origin = cls(*[float(v) for v in position], float(data['yaw']),
                       world_frame=data['world_frame'], local_frame=data['local_frame'],
                       session_id=data['session_id'], stamp_ns=data['stamp_ns'])
            if data.get('session_frame', origin.session_frame) != origin.session_frame:
                raise ValueError('origin session/frame binding mismatch')
            return origin
        except (KeyError, TypeError, OverflowError) as error:
            raise ValueError('invalid origin metadata') from error
