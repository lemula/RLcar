import time
from types import SimpleNamespace as NS

from nav_msgs.msg import Odometry
from rclpy.time import Time
import pytest

from state_receive.pipeline_diagnostics import PipelineTrace
from truck_path_tracking.pure_pursuit_controller import PurePursuitController
from truck_path_tracking.safety_supervisor import SafetySupervisor


@pytest.mark.parametrize('controller', ['pp', 'safety'])
def test_subscriber_accept_reject_records_do_not_bypass_validation(tmp_path, controller):
    trace = PipelineTrace(controller, tmp_path)
    now = time.time_ns()
    trips = []
    node = NS(pipeline_trace=trace, get_clock=lambda: NS(now=lambda: Time(nanoseconds=now)),
              path_frame='world', expected_child='rear_axle', expected_frame='world',
              max_pose_age=.25, pose_timeout=.25, last_stamp_ns=None,
              session=NS(origin=None), publish_zero=lambda *args: None,
              trip=trips.append, max_measured_speed=1.)
    message = Odometry()
    message.header.frame_id, message.child_frame_id = 'wrong', 'rear_axle'
    message.header.stamp = Time(nanoseconds=now).to_msg()
    message.pose.pose.orientation.w = 1.
    callback = (PurePursuitController.odom_callback if controller == 'pp'
                else SafetySupervisor.odom_callback)
    try:
        callback(node, message)
        assert trace.snapshot()['counts']['odom_reject'] == 1
        assert 'odom_accept' not in trace.snapshot()['counts']
        message.header.frame_id = 'world'
        callback(node, message)
        assert trace.snapshot()['counts']['odom_accept'] == 1
        assert trace.snapshot()['counts']['odom_callback'] == 2
        if controller == 'pp':
            assert node.current_odom.header == message.header
        else:
            assert len(trips) == 1
    finally:
        trace.close()
