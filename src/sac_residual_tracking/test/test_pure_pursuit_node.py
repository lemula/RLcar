import json
import math
import time

from nav_msgs.msg import Odometry
import numpy as np
import pytest
import rclpy
from rclpy.duration import Duration
from std_msgs.msg import Bool, Float32

from sac_residual_tracking.pure_pursuit_node import PurePursuitSacNode
from sac_residual_tracking.history_target.observations import (
    FEATURE_NAMES, FEATURE_SCALES, PATH_FEATURE_NAMES, PATH_FEATURE_SCALES,
    PATH_TARGET_PROTOCOL, ObservationHistory, path_observation_features,
)
from py_car_pid_tracking.controller import PreviewPidTracker, PidSettings
from truck_path_tracking.path_utils import Waypoint
from truck_path_tracking.tracking_errors import PreviewErrorTracker


class Sink:
    def __init__(self): self.values = []
    def publish(self, message): self.values.append(message)


class Policy:
    def act(self, observation): return 2.
    def close(self): pass


class PathPolicy(Policy):
    def __init__(self, *args, allow_path_history):
        assert allow_path_history
        self.protocol = PATH_TARGET_PROTOCOL
        self.feature_names = FEATURE_NAMES + PATH_FEATURE_NAMES
        self.history = ObservationHistory(32, path_target=True)

    def act(self, observation):
        assert observation.shape == (512,)
        return super().act(observation)


@pytest.fixture
def node(tmp_path, request, monkeypatch):
    path = tmp_path/'path.yaml'
    path_target = getattr(request, 'param', None) == PATH_TARGET_PROTOCOL
    waypoints = ' - {x: 0., y: 0.}\n - {x: 4., y: 0.}\n'
    model_args = []
    if path_target:
        from sac_residual_tracking import history_adapter
        monkeypatch.setattr(history_adapter, 'HistoryTargetPolicy', PathPolicy)
        waypoints = (' - {x: 0., y: 0.}\n - {x: 0.4, y: 0.}\n - {x: 1., y: 0.12}\n'
                     ' - {x: 1.6, y: 0.12}\n - {x: 4., y: 0.2}\n')
        model_args = ['-p', 'compensation_enabled:=true', '-p', 'max_pose_age:=0.85']
    path.write_text('frame_id: mocap_world\nwaypoints:\n' + waypoints)
    rclpy.init(args=['--ros-args', '-p', 'path_file:='+str(path),
                    '-p', 'output_enabled:=false', '-p', 'steering_sign:=-1.0',
                    '-p', 'control_rate:=20.0', *model_args])
    n = PurePursuitSacNode()
    for key in ['raw_steering_pub', 'raw_speed_pub', 'valid_pub', 'observation_pub',
                'residual_pub', 'rl_status_pub', 'heading_error_pub', 'preview_error_pub']:
        setattr(n, key, Sink())
    yield n
    n.destroy_node()
    rclpy.shutdown()


def feed(n, x=0., y=.1, yaw=.1, age_s=0.):
    m = Odometry()
    m.header.frame_id, m.child_frame_id = 'mocap_world', 'rear_axle'
    m.header.stamp = (n.get_clock().now() - Duration(seconds=age_s)).to_msg()
    m.pose.pose.position.x, m.pose.pose.position.y = x, y
    m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
    m.twist.twist.linear.x, m.twist.twist.angular.z = .2, .03
    n.odom_callback(m)
    n.command_callback(Float32(data=-.02))


def test_observation_contains_errors_and_correct_sign_once(node):
    feed(node)
    node.control_loop()
    errors = node.tracking_errors
    assert errors['heading_error_rad'] == pytest.approx(.1)
    assert errors['preview_error_m'] == pytest.approx(.1+.5*math.sin(.1))
    obs = np.asarray(node.observation_pub.values[-1].data).reshape(24, 11)
    frame = obs[-1]*FEATURE_SCALES
    assert frame[0] == pytest.approx(.1)
    assert frame[2] == pytest.approx(errors['preview_error_m'])
    assert frame[5] == pytest.approx(.02)
    assert frame[8] == pytest.approx(.2)
    assert frame[9] == pytest.approx(.03)
    assert frame[10] == pytest.approx(math.radians(node.base_deg))
    assert np.allclose(obs, obs[0])
    assert node.raw_speed_pub.values[-1].data == 0.
    assert not node.valid_pub.values[-1].data


@pytest.mark.parametrize('node', [PATH_TARGET_PROTOCOL], indirect=True)
def test_path_target_uses_delayed_preview_path_and_reports_model_shape(node):
    feed(node, age_s=.4)
    node.control_loop()
    assert node.reason == 'preview_only: motion output disabled'
    obs = np.asarray(node.observation_pub.values[-1].data).reshape(32, 16)
    assert np.allclose(obs, obs[0])
    pid = PreviewPidTracker(node.waypoints, PidSettings())
    result = pid.update(0., .1, .1, .05, False)
    frame = obs[-1] * (FEATURE_SCALES + PATH_FEATURE_SCALES)
    expected = path_observation_features(pid.path, result.error.path_index, .4)
    assert frame[11] == pytest.approx(.4, abs=.05)
    assert frame[12:] == pytest.approx(expected[1:])
    assert frame[10] == pytest.approx(math.radians(node.base_deg))
    assert node.fused_deg == pytest.approx(node.base_deg + .1)
    assert node.raw_steering_pub.values[-1].data == 0.
    assert node.raw_speed_pub.values[-1].data == 0.

    node.publish_status()
    status = json.loads(node.rl_status_pub.values[-1].data)
    assert status['model_loaded']
    assert status['model_protocol'] == PATH_TARGET_PROTOCOL
    assert status['window_len'] == 32
    assert status['observation_dim'] == 512
    assert status['feature_order'] == list(FEATURE_NAMES + PATH_FEATURE_NAMES)

    node.safety_callback(Bool(data=True))
    assert not node.policy.history.history


def test_fused_residual_precedes_safety_and_sign_conversion(node):
    node.output_enabled = node.compensation_enabled = True
    node.policy = Policy()
    feed(node)
    node.control_loop()
    assert node.fused_deg == pytest.approx(node.base_deg+.1)
    assert node.raw_steering_pub.values[-1].data == pytest.approx(-math.radians(node.fused_deg))


@pytest.mark.parametrize('fault', ['model', 'command', 'pose', 'exception', 'nan', 'deadline'])
def test_fault_zeroes_motion_and_clears_history(node, fault):
    node.output_enabled = node.compensation_enabled = True
    node.policy = Policy()
    feed(node)
    if fault == 'model': node.policy = None
    if fault == 'command': node.command_time -= 1.
    if fault == 'pose': node.last_pose_receive_time = None
    def bad(obs):
        if fault == 'exception': raise RuntimeError('test inference failure')
        if fault == 'nan': return float('nan')
        time.sleep(.06)
        return 1.
    if fault in {'exception', 'nan', 'deadline'}: node.policy.act = bad
    node.control_loop()
    assert node.raw_speed_pub.values[-1].data == 0.
    assert node.raw_steering_pub.values[-1].data == 0.
    assert not node.valid_pub.values[-1].data
    assert not node.history.history
    assert node.residual.residual == 0.
    if fault in {'exception', 'nan', 'deadline'}: assert node.policy is None


def test_safety_transition_and_goal_clear_residual(node):
    feed(node)
    node.control_loop()
    node.safety_callback(Bool(data=True))
    assert not node.history.history
    feed(node, x=4., y=0., yaw=0.)
    node.control_loop()
    assert node.goal_reached
    assert not node.history.history
    assert node.raw_speed_pub.values[-1].data == 0.


def test_error_projection_matches_existing_pid_on_curve():
    points = [Waypoint(i*.1, .2*math.sin(i*.1)) for i in range(101)]
    error_tracker = PreviewErrorTracker(points)
    pid = PreviewPidTracker(points, PidSettings(max_preview_error=2.))
    for x in np.linspace(0., 8., 50):
        y, yaw = .2*math.sin(x)+.04, .2*math.cos(x)+.03
        e = error_tracker.update(x, y, yaw, .5)
        expected = pid.update(x, y, yaw, .05, False).error
        assert e['heading_error_rad'] == pytest.approx(expected.heading_error)
        assert e['preview_error_m'] == pytest.approx(expected.preview_error)
        assert e['reference_curvature_per_m'] == pytest.approx(expected.ref_curvature)


def test_first_projection_and_reset_can_start_mid_path():
    points = [Waypoint(i*.01, 0.) for i in range(301)]
    points += [Waypoint(3., i*.01) for i in range(1, 301)]
    for _ in range(2):
        tracker = PreviewErrorTracker(points)
        e = tracker.update(3., 1.5, math.pi/2, .5)
        assert e['heading_error_rad'] == pytest.approx(0.)
        assert e['preview_error_m'] == pytest.approx(0.)
        assert e['reference_y_m'] == pytest.approx(2.)


def test_duplicate_points_keep_training_curvature_convention():
    points = [Waypoint(x,y) for x,y in [(0.,0.),(.5,0.),(.5,0.),(.5,.5),(1.,.5)]]
    e = PreviewErrorTracker(points).update(0., 0., 0., .5)
    expected = PreviewPidTracker(points, PidSettings()).update(0.,0.,0.,.05,False).error
    assert e['reference_curvature_per_m'] == pytest.approx(expected.ref_curvature)


def test_cross_track_fault_after_tracking_clears_history(node):
    node.output_enabled = node.compensation_enabled = True
    node.policy = Policy()
    feed(node)
    node.control_loop()
    assert node.history.history
    feed(node, y=2.)
    node.control_loop()
    assert node.reason == 'cross-track error exceeds limit'
    assert not node.history.history
    assert node.residual.residual == 0.
    assert not node.valid_pub.values[-1].data
