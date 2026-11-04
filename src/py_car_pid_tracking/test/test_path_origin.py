import math

import pytest

from state_receive.local_frame import LocalOrigin
from truck_path_tracking.path_utils import Waypoint
from py_car_pid_tracking.path_origin import rebase_points, recorded_origin


def test_recorded_world_route_is_preserved_in_a_new_startup_frame():
    old = LocalOrigin(4., 1., .4, math.pi / 2, session_id='old')
    new = LocalOrigin(3., 2., .4, 0., session_id='new')
    points = [Waypoint(0., 0., 0., .15), Waypoint(2., 0., .1, .1)]
    converted = rebase_points(points, old, new)
    assert (converted[0].x, converted[0].y, converted[0].yaw) == pytest.approx((1., -1., math.pi/2))
    for a, b in zip(points, converted):
        wa, ya = old.to_world((a.x, a.y, 0.), a.yaw)
        wb, yb = new.to_world((b.x, b.y, 0.), b.yaw)
        assert wb == pytest.approx(wa)
        assert yb == pytest.approx(ya)
        assert a.speed == b.speed


def test_rebase_rejects_unrelated_worlds():
    with pytest.raises(ValueError, match='world frames'):
        rebase_points([], LocalOrigin(0.,0.,0.,0.),
                      LocalOrigin(0.,0.,0.,0.,world_frame='another_world'))


def test_template_has_no_bound_origin_but_bad_recorded_metadata_is_rejected(tmp_path):
    path = tmp_path/'path.yaml'
    path.write_text('frame_id: tracking_local\nwaypoints: []\n')
    assert recorded_origin(path, 'tracking_local') is None
    path.write_text('local_origin: {version: 2}\n')
    with pytest.raises(ValueError):
        recorded_origin(path, 'tracking_local')
