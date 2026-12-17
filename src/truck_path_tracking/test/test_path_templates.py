"""Check start-relative paths and projection at a closed route's seam."""

import math
from types import SimpleNamespace

import pytest

from truck_path_tracking.path_utils import Waypoint, cumulative_lengths, load_path
from truck_path_tracking.pure_pursuit_controller import PurePursuitController


def test_site_template_is_translated_and_rotated_at_the_first_pose(tmp_path):
    route = tmp_path / "site.yaml"
    route.write_text(
        "frame_id: test_area\n"
        "reference_point: rear_axle_center\n"
        "waypoints:\n"
        "  - {x: 10, y: 2, yaw: 1.5707963267948966, speed: 0.15}\n"
        "  - {x: 9, y: 4, yaw: 3.141592653589793, speed: 0.15}\n",
        encoding="utf-8",
    )
    assert load_path(str(route))[0] == "test_area"
    frame, points = load_path(str(route), local_frame="tracking_local")
    assert frame == "tracking_local"
    assert points[0] == Waypoint(0.0, 0.0, 0.0, 0.15)
    assert (points[1].x, points[1].y, points[1].yaw) == pytest.approx(
        (2.0, 1.0, math.pi / 2)
    )


def test_closed_route_initial_projection_stays_on_outgoing_branch():
    points = [Waypoint(x, y) for x, y in [
        (0, 0), (1, 0), (1, 1), (-1, 1), (-1, 0), (0, 0),
    ]]
    node = SimpleNamespace(
        waypoints=points,
        cumulative=cumulative_lengths(points),
        session=SimpleNamespace(closed=True),
        current_segment=0,
        have_projection=False,
        search_ahead=2,
        search_back=0,
    )
    _, segment, station, *_ = PurePursuitController.closest_projection(node, -0.02, 0)
    assert segment == 0
    assert station == 0.0
