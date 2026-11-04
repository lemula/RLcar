"""Verify exported data survives a stop and rejects stale/frame-mismatched state."""
import csv
import json
import math
import time

import pytest
import rclpy
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool, String

from tracking_experiment.core import project
from tracking_experiment.recorder import ExperimentRecorder


@pytest.fixture
def recorder(tmp_path):
    rclpy.init(args=['--ros-args', '-p', 'results_root:='+str(tmp_path),
                    '-p', 'checkpoint_interval_s:=3600.0'])
    node = ExperimentRecorder()
    yield node
    node.close()
    node.destroy_node()
    rclpy.try_shutdown()


def state(node, frame='session_a', x=.5, y=.1):
    message = Odometry()
    message.header.frame_id = frame
    message.child_frame_id = 'rear_axle'
    message.header.stamp = node.get_clock().now().to_msg()
    message.pose.pose.position.x, message.pose.pose.position.y = x, y
    message.pose.pose.orientation.w = 1.
    message.twist.twist.linear.x = .4
    node.observe('odom', message)
    node.observe('localization_valid', Bool(data=True))


def reference(node, frame='session_a'):
    message = Path()
    message.header.frame_id = frame
    for x in [0., 1.]:
        pose = PoseStamped()
        pose.pose.position.x = x
        message.poses.append(pose)
    node.path_callback(message)


def test_projection_endpoint_and_sign():
    assert project(.5, -.2, math.pi/2, [[0, 0], [1, 0]])[:2] == pytest.approx([-.2, math.pi/2])
    assert project(2, 0, 0, [[0, 0], [1, 0]])[0] == pytest.approx(1.)
    assert project(0, 0, 0, [[0, 0], [0, 0]]) is None


def test_stop_flushes_partial_csv_and_plots(recorder):
    node = recorder
    reference(node)
    state(node)
    node.observe('safety_enabled', Bool(data=True))
    node.sample()
    node.observe('localization_valid', Bool(data=False))
    node.observe('safety_enabled', Bool(data=False))
    node.sample()
    node.request_export('test_stop')
    node.future.result(timeout=30)
    rows = list(csv.DictReader((node.directory/'tracking.csv').open()))
    assert rows[-2]['state_usable'] == 'True'
    assert float(rows[-2]['cross_track_error_m']) == pytest.approx(.1)
    assert rows[-1]['cross_track_error_m'] == ''
    summary = json.loads((node.directory/'summary.json').read_text())
    assert summary['metric_samples'] == 1
    assert summary['cross_track_rmse_m'] == pytest.approx(.1)
    assert summary['stop_events'][0]['kind'] == 'tracking_stopped'
    assert summary['plots_exported']
    assert (node.directory/'trajectory.png').stat().st_size > 1000
    assert (node.directory/'errors.png').stat().st_size > 1000
    assert not node.get_publishers_info_by_topic('/truck/cmd_throttle')


def test_stale_and_changed_frame_do_not_produce_errors(recorder):
    reference(recorder)
    state(recorder, frame='session_b')
    recorder.sample()
    assert not recorder.rows[-1]['state_usable']
    assert recorder.rows[-1]['cross_track_error_m'] is None
    state(recorder)
    recorder.received['odom'] = time.monotonic()-1.
    recorder.sample()
    assert not recorder.rows[-1]['state_usable']
    reference(recorder, 'session_b')
    assert len(recorder.paths) == 2


def test_bad_json_and_empty_shutdown_still_export(recorder):
    recorder.observe('stm32', String(data='{"drive":NaN}'))
    assert 'stm32' not in recorder.cache
    recorder.observe('stm32', String(data='{"pwm":[1500]}'))
    recorder.sample()
    assert recorder.rows[-1]['stm32_drive_pwm_us'] is None
    recorder.close()
    summary = json.loads((recorder.directory/'summary.json').read_text())
    assert summary['metric_samples'] == 0
    assert summary['cross_track_rmse_m'] is None
    assert summary['plots_exported']


def test_directory_names_do_not_overwrite(recorder):
    other = ExperimentRecorder()
    try:
        assert other.directory != recorder.directory
    finally:
        other.close()
        other.destroy_node()


def test_offline_recovery_ignores_partial_final_line(recorder):
    from tracking_experiment.export_results import recover
    reference(recorder)
    state(recorder)
    recorder.observe('safety_enabled', Bool(data=True))
    recorder.sample()
    recorder.close()
    with (recorder.directory/'tracking.csv').open('a') as fp:
        fp.write('partial,broken,line')
    recover(recorder.directory)
    summary = json.loads((recorder.directory/'summary.json').read_text())
    assert summary['export_cause'] == 'offline_recovery'
    assert summary['metric_samples'] == 1
    assert summary['plots_exported']
