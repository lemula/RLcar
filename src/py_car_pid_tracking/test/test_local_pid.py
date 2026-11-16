import json
import time
from types import SimpleNamespace as NS

from nav_msgs.msg import Odometry
import pytest
import rclpy
from std_msgs.msg import Bool, String
import yaml

from state_receive.local_frame import LocalOrigin
from py_car_pid_tracking.pid_node import PidTrackingNode


class Sink:
    def __init__(self):
        self.values = []

    def publish(self, message):
        self.values.append(message)


@pytest.fixture
def node(tmp_path):
    path = tmp_path/'local.yaml'
    path.write_text('frame_id: tracking_local\nwaypoints:\n'
                    '  - {x: 0.0, y: 0.0}\n  - {x: 4.0, y: 0.0}\n')
    rclpy.init(args=['--ros-args','-p',f'path_file:={path}',
                    '-p','use_local_coordinates:=true'])
    value = PidTrackingNode()
    for name in ['steering_pub','speed_pub','valid_pub','path_pub']:
        setattr(value, name, Sink())
    yield value
    value.destroy_node()
    rclpy.shutdown()


def origin(node, session='a', x=4., stamp=None):
    return LocalOrigin(x,2.,.4,0.,session_id=session,
                       stamp_ns=stamp or node.get_clock().now().nanoseconds-1_000_000)


def pose(node, stamp=None):
    message = Odometry()
    message.header.frame_id = node.origin.session_frame if node.origin else 'tracking_local__a'
    message.header.stamp = node.get_clock().now().to_msg()
    if stamp is not None:
        message.header.stamp.sec = stamp // 10**9
        message.header.stamp.nanosec = stamp % 10**9
    message.child_frame_id = 'rear_axle'
    message.pose.pose.orientation.w = 1.
    return message


def test_local_pid_waits_for_origin_even_with_pose_and_validity(node):
    node.odom_callback(pose(node))
    node.valid_callback(Bool(data=True))
    assert not node.inputs_ready(time.monotonic())[0]
    node.origin_callback(String(data=json.dumps(origin(node).as_dict())))
    node.odom_callback(pose(node))
    assert node.inputs_ready(time.monotonic())[0]


def test_origin_change_latches_stop_until_disabled_reload_and_fresh_state(node):
    first = origin(node)
    node.origin_callback(String(data=json.dumps(first.as_dict())))
    second = origin(node,session='b',x=5.)
    node.origin_callback(String(data=json.dumps(second.as_dict())))
    assert 'changed' in node.origin_fault
    assert node.speed_pub.values[-1].data == 0.
    node.safety_enabled = True
    response = node.reload_path(None,NS(success=False,message=''))
    assert not response.success
    node.safety_enabled = False
    response = node.reload_path(None,NS(success=False,message=''))
    assert response.success
    assert node.origin == second and node.origin_fault is None
    assert node.current_pose is None
    assert node.last_valid_true_time is None
    node.odom_callback(pose(node,second.stamp_ns-1))
    assert node.current_pose is None
    assert 'predates' in node.pose_fault
    node.odom_callback(pose(node))
    node.valid_callback(Bool(data=True))
    assert node.inputs_ready(time.monotonic())[0]


def test_recorded_path_reload_preserves_its_world_location(node):
    current = origin(node,x=3.)
    node.origin_callback(String(data=json.dumps(current.as_dict())))
    node.valid_callback(Bool(data=True))
    assert node.last_valid_true_time is not None
    data = yaml.safe_load(open(node.path_file))
    data['local_origin'] = origin(node,x=4.).as_dict()
    with open(node.path_file,'w') as stream:
        yaml.safe_dump(data,stream)
    response = node.reload_path(None,NS(success=False,message=''))
    assert response.success
    assert node.last_valid_true_time is None
    assert node.points[0].x == pytest.approx(1.)
    assert node.points[1].x == pytest.approx(5.)


def test_malformed_origin_stays_invalid(node):
    node.origin_callback(String(data='{"version":2}'))
    assert node.origin_fault
    assert not node.valid_pub.values[-1].data


def test_new_session_odometry_before_its_metadata_cannot_drive(node):
    first = origin(node)
    node.origin_callback(String(data=json.dumps(first.as_dict())))
    node.odom_callback(pose(node))
    node.valid_callback(Bool(data=True))
    assert node.inputs_ready(time.monotonic())[0]
    new_pose = pose(node)
    new_pose.header.frame_id = origin(node, session='b').session_frame
    node.odom_callback(new_pose)
    node.control_loop()
    assert not node.inputs_ready(time.monotonic())[0]
    assert not node.valid_pub.values[-1].data
    assert node.speed_pub.values[-1].data == node.steering_pub.values[-1].data == 0.


def test_bad_metadata_cannot_be_cleared_by_reloading_an_old_origin(node):
    node.origin_callback(String(data=json.dumps(origin(node).as_dict())))
    node.origin_callback(String(data='{"version":2}'))
    assert node.pending_origin is None
    response = node.reload_path(None, NS(success=False, message=''))
    assert not response.success
