import time
from types import SimpleNamespace as NS

from nav_msgs.msg import Odometry
from rclpy.time import Time

from state_receive.pipeline_diagnostics import PipelineTrace
from py_car_pid_tracking.pid_node import PidTrackingNode


def test_pid_records_rejection_and_acceptance_without_reusing_bad_pose(tmp_path):
    trace = PipelineTrace('pid', tmp_path)
    now = time.time_ns()
    node = NS(pipeline_trace=trace, get_clock=lambda: NS(now=lambda: Time(nanoseconds=now)),
              path_frame='world', expected_child='rear_axle', use_local=False,
              max_pose_age=.25, last_source_stamp=None)
    message = Odometry()
    message.header.frame_id, message.child_frame_id = 'wrong', 'rear_axle'
    message.header.stamp = Time(nanoseconds=now).to_msg()
    message.pose.pose.orientation.w = 1.
    try:
        PidTrackingNode.odom_callback(node, message)
        assert node.current_pose is None
        assert trace.snapshot()['latest']['odom_reject']['reason'] == 'path/odometry frame mismatch'
        message.header.frame_id = 'world'
        PidTrackingNode.odom_callback(node, message)
        assert node.current_pose == (0., 0., 0.)
        assert trace.snapshot()['counts']['odom_accept'] == 1
    finally:
        trace.close()
