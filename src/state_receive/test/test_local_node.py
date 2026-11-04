import json
import math
from types import SimpleNamespace as NS

from nav_msgs.msg import Odometry
import pytest

from state_receive.mocap_pose_adapter import MocapPoseAdapter


class Sink:
    def __init__(self):
        self.values = []

    def publish(self, message):
        self.values.append(message)

    def sendTransform(self, message):
        self.values.append(message)


def harness():
    return NS(local_origin=None, local_session='a', world_frame='mocap_world',
              local_frame='tracking_local', origin_pub=Sink(), origin_tf=Sink(),
              local_pub=Sink(), local_valid_pub=Sink(), valid_pub=Sink())


def world_odom():
    message = Odometry()
    message.header.frame_id = 'mocap_world'
    message.header.stamp.sec = 100
    message.child_frame_id = 'rear_axle'
    message.pose.pose.position.x = 4.
    message.pose.pose.position.y = 2.
    message.pose.pose.position.z = .4
    message.pose.pose.orientation.z = math.sin(math.pi / 4)
    message.pose.pose.orientation.w = math.cos(math.pi / 4)
    message.twist.twist.linear.x = .15
    message.twist.twist.angular.z = .1
    return message


def test_local_publication_zeroes_first_pose_without_mutating_world_or_twist():
    node, message = harness(), world_odom()
    state = NS(position=(4., 2., .4), yaw=math.pi / 2)
    MocapPoseAdapter.publish_local(node, message, state)
    local = node.local_pub.values[-1]
    assert (local.pose.pose.position.x, local.pose.pose.position.y, local.pose.pose.position.z) == (0.,0.,0.)
    assert (local.pose.pose.orientation.z, local.pose.pose.orientation.w) == (0.,1.)
    assert local.header.frame_id == 'tracking_local__a'
    assert local.header.stamp == message.header.stamp
    assert local.child_frame_id == 'rear_axle'
    assert local.twist == message.twist
    assert message.header.frame_id == 'mocap_world'
    assert message.pose.pose.position.x == 4.
    origin = json.loads(node.origin_pub.values[-1].data)
    assert origin['position'] == [4.,2.,.4]
    assert origin['stamp_ns'] == 100_000_000_000
    transforms = node.origin_tf.values[0]
    assert all(t.header.frame_id == 'mocap_world' for t in transforms)
    assert {t.child_frame_id for t in transforms} == {'tracking_local', 'tracking_local__a'}


def test_fault_and_recovery_keep_origin_fixed_and_do_not_republish_static_tf():
    node, message = harness(), world_odom()
    MocapPoseAdapter.publish_local(node, message, NS(position=(4.,2.,.4),yaw=math.pi/2))
    first = node.local_origin
    MocapPoseAdapter.set_invalid(node, 'lost tracking')
    assert not node.local_valid_pub.values[-1].data
    assert node.local_origin == first
    message.header.stamp.sec = 101
    MocapPoseAdapter.publish_local(node, message, NS(position=(3.5,3.,.5),yaw=math.pi/2+.2))
    local = node.local_pub.values[-1]
    assert (local.pose.pose.position.x,local.pose.pose.position.y,local.pose.pose.position.z) == pytest.approx((1.,.5,.1))
    assert node.local_origin == first
    assert len(node.origin_pub.values) == len(node.origin_tf.values) == 1
    assert node.local_valid_pub.values[-1].data
