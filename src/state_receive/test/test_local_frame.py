import math

import pytest

from state_receive.local_frame import LocalOrigin


def test_origin_pose_is_exactly_zero_even_with_nonzero_yaw_and_height():
    origin = LocalOrigin(4.0, .05, .37, 2.7)
    position, yaw = origin.to_local((4.0, .05, .37), 2.7)
    assert position == (0.0, 0.0, 0.0)
    assert yaw == 0.0


def test_local_x_is_initial_heading_and_y_is_left():
    origin = LocalOrigin(4.0, 2.0, .4, math.pi / 2)
    p, yaw = origin.to_local((3.0, 4.0, .7), math.pi / 2 + .2)
    assert p == pytest.approx((2., 1., .3))
    assert yaw == pytest.approx(.2)


def test_forward_inverse_and_metadata_roundtrip():
    origin = LocalOrigin(2., -3., .4, -.9, session_id='a', stamp_ns=123456789)
    local = ((2.1, -1., .02), .3)
    position, yaw = origin.to_local(*origin.to_world(*local))
    assert position == pytest.approx(local[0])
    assert yaw == pytest.approx(local[1])
    assert LocalOrigin.from_dict(origin.as_dict()) == origin


def test_yaw_wrap_and_frozen_origin():
    origin = LocalOrigin(0., 0., 0., math.pi - .1)
    _, yaw = origin.to_local((0., 0., 0.), -math.pi + .1)
    assert yaw == pytest.approx(.2)
    with pytest.raises(AttributeError):
        origin.x = 4


@pytest.mark.parametrize('data', [
    {'x': float('nan')}, {'world_frame': 'tracking_local'},
    {'session_id': ''}, {'stamp_ns': -1}, {'stamp_ns': 1.5},
])
def test_invalid_origin_rejected(data):
    with pytest.raises(ValueError):
        LocalOrigin(**{**dict(x=0., y=0., z=0., yaw=0.), **data})


def test_invalid_pose_or_metadata_rejected():
    origin = LocalOrigin(0., 0., 0., 0.)
    with pytest.raises(ValueError):
        origin.to_local((float('nan'), 0., 0.), 0.)
    with pytest.raises(ValueError):
        LocalOrigin.from_dict({'version': 1})
