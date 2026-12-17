import json
import math
from pathlib import Path

import numpy as np
import pytest
import rclpy
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, Float32, String
from state_receive.local_frame import LocalOrigin

from eth_shadow.adapter import Shadow, Template, TEST_PATHS
from eth_shadow.check_paths import sample
from eth_shadow.node import PATH, ShadowNode
from eth_shadow.policy import Student, model_dir, replay
from eth_shadow.protocol import steering_command


def test_archived_windows():
    result = replay(model_dir())
    assert result['windows'] == 585 and result['cases'] == 84


def test_bad_window():
    model = Student(model_dir())
    for x in [np.zeros((15, 14)), np.full((16, 14), np.nan)]:
        with pytest.raises(ValueError):
            model.predict(x)


def test_limits():
    assert steering_command(29., 12.) == (30., 1.)
    assert steering_command(0., -7.) == (-5., -5.)


@pytest.mark.parametrize('name, count, length', [
    ('1lane.yaml', 232, 5.769712),
    ('2u.yaml', 734, 18.321061),
    ('38.yaml', 873, 21.792005),
    ('4s.yaml', 101, 10.924247),
    ('5right.yaml', 184, 4.561593),
    ('6tanh.yaml', 241, 5.978790),
])
def test_test_paths(name, count, length):
    route = Template(name)
    assert route.file == TEST_PATHS / name
    assert len(route.xy) == count
    assert route.s[-1] == pytest.approx(length)
    assert np.allclose(route.xy[0], 0.) and route.yaw[0] == 0.
    assert route.closed == (name == '38.yaml')
    for s in route.s:
        x, y, yaw, curvature = sample(route, s)
        station, ey, heading, preview = route.measure(x, y, yaw, .15)
        assert station == pytest.approx(s, abs=1e-5)
        assert abs(ey) < 1e-5 and abs(heading) < 1e-5
        assert preview[0] == pytest.approx(curvature, abs=1e-5)
    if name == '2u.yaml':
        assert route.xy[-1] == pytest.approx([0., 2.84678])


def test_intersection_progress():
    route = Template('38.yaml')
    x, y, yaw, _ = sample(route, 1.246)
    for s in (1.246, 12.142):
        route.station = s - .01
        station, *_ = route.measure(x, y, yaw, .15)
        assert abs(station - s) < .01
    route.station = route.s[-1] - .01
    assert route.measure(0., 0., 0., .15)[0] == pytest.approx(route.s[-1])


def test_sequence(tmp_path):
    path = tmp_path / 'line.yaml'
    path.write_text('frame_id: tracking_local\npath_type: local_template\nwaypoints:\n' +
                    ''.join(f'  - {{x: {i}, y: 0, yaw: 0}}\n' for i in range(4)))
    s = Shadow(Template(path), Student(model_dir()))
    a = s.step(10**9, .2, .1, math.pi-.01, .4, .01, .1, math.radians(2.))
    assert np.allclose(s.history[0], s.history[-1])
    assert a['raw'][0:4] == pytest.approx([.1, 0., math.pi-.01, 0.])
    assert a['raw'][7:9] == pytest.approx([2., 0.])
    b = s.step(1050000000, .22, .11, -math.pi+.01, .4, .01, .1, math.radians(3.))
    assert b['raw'][1:4:2] == pytest.approx([.2, .4])
    assert b['raw'][7:9] == pytest.approx([3., a['virtual_steering_deg']])
    s.reset()
    assert len(s.history) == 0 and s.virtual_deg == 0.


@pytest.fixture
def node():
    rclpy.init(args=[])
    n = ShadowNode()
    try:
        yield n
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


def populate(n):
    origin = LocalOrigin(0., 0., 0., 0., session_id='test')
    n.on_origin(String(data=json.dumps(origin.as_dict())))
    m = Odometry()
    m.header.stamp = n.get_clock().now().to_msg()
    m.header.frame_id = origin.session_frame
    m.child_frame_id = 'rear_axle'
    m.pose.pose.orientation.w = 1.
    m.twist.twist.linear.x = .4
    for key, msg in [('odom', m), ('wheel', Float32(data=.01)),
                     ('pose_ok', Bool(data=True)), ('wheel_ok', Bool(data=True))]:
        n.callback_for(key)(msg)
    return m


def test_diagnostics_only(node):
    assert node.output.topic_name == '/eth/shadow/status'
    assert not any(p.topic_name.startswith(('/tracking/', '/truck/', '/vehicle/'))
                   for p in node.publishers)
    with pytest.raises(ValueError):
        node.evaluate()
    populate(node)
    node.tick()
    assert len(node.model.history) == 16
    node.tick()
    assert not node.model.history
    node.tick()
    assert not node.model.history


@pytest.mark.parametrize('issue', ['pose_ok', 'wheel_ok', 'wheel', 'frame', 'nan', 'slow'])
def test_reject(node, issue):
    msg = populate(node)
    if issue in ('pose_ok', 'wheel_ok'):
        node.callback_for(issue)(Bool(data=False))
    elif issue == 'wheel':
        node.inputs['wheel'] = (0., Float32(data=.1))
    elif issue == 'frame':
        msg.header.frame_id = 'tracking_local__wrong'
    elif issue == 'slow':
        msg.twist.twist.linear.x = .02
    else:
        msg.twist.twist.angular.z = float('nan')
    with pytest.raises(ValueError):
        node.evaluate()
    node.tick()
    assert not node.model.history and node.model.virtual_deg == 0.
