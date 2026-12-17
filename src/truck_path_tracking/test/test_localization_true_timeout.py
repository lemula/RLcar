"""Bounded localization grace with captured outputs, without ROS or serial startup."""
from types import MethodType, SimpleNamespace as NS
from unittest.mock import Mock

from nav_msgs.msg import Odometry
from rclpy.time import Time
from std_msgs.msg import Bool
import pytest

from truck_path_tracking.safety_supervisor import SafetySupervisor
from truck_path_tracking.pure_pursuit_controller import PurePursuitController


class Clock:
    def __init__(self):
        self.ns = 10_000_000_000

    def now(self):
        return Time(nanoseconds=self.ns)

    def advance(self, seconds):
        self.ns += round(seconds * 1e9)


class Sink:
    def __init__(self):
        self.values = []

    def publish(self, message):
        self.values.append(message.data)


@pytest.fixture(autouse=True)
def allow_captured_zero_publish(monkeypatch):
    monkeypatch.setattr('rclpy.ok', lambda: True)


def bind(node, cls, names):
    for name in names:
        setattr(node, name, MethodType(getattr(cls, name), node))


def safety():
    clock = Clock()
    node = NS(get_clock=lambda: clock, get_logger=Mock(),
              enabled=True, software_emergency_stop=False, emergency_stop=False,
              require_localization_valid=True, localization_valid=False,
              last_localization_time=None, last_localization_true_time=None,
              localization_valid_timeout=.25, command_timeout=.25, pose_timeout=.25,
              expected_frame='mocap_world',
              require_emergency_topic=False, emergency_timeout=.25, last_emergency_time=None,
              require_connection=True, connected=True, connection_timeout=.25,
              required_firmware='cmd-zgt6-tft-adc-4', firmware_ok=True, firmware_timeout=.35,
              require_feedback=True, feedback_valid=True, feedback_angle=.01, feedback_timeout=.35,
              controller_valid=True, goal_latched=False, measured_speed=.3,
              max_measured_speed=1., last_automatic_stop=None,
              desired_steer=.1, desired_speed=.15, output_steer=0., output_speed=0.,
              max_steer=.52, max_speed=.25, max_steering_rate=.4, period=.02,
              max_acceleration=.3, max_deceleration=.8)
    for name in ('speed_pub', 'steering_pub', 'state_pub', 'software_estop_pub'):
        setattr(node, name, Sink())
    bind(node, SafetySupervisor, ('localization_callback', 'state_is_fresh', '_fresh',
         'timer_callback', 'immediate_stop', 'trip', 'feedback_valid_callback', 'odom_callback'))
    node.rate_limit = SafetySupervisor.rate_limit
    refresh_safety_inputs(node)
    return node, clock


def refresh_safety_inputs(node):
    for name in ('last_steering_time', 'last_speed_time', 'last_valid_time', 'last_pose_time',
                 'last_connection_time', 'last_firmware_time', 'last_feedback_time',
                 'last_feedback_valid_time'):
        setattr(node, name, node.get_clock().now())


def test_safety_never_true_is_blocked_even_with_false_heartbeats():
    node, clock = safety()
    for _ in range(3):
        node.localization_callback(Bool(data=False))
        assert node.last_localization_true_time is None
        assert node.state_is_fresh() == (False, 'no valid localization received')
        clock.advance(.02)


def test_safety_26ms_false_pulse_does_not_stop_and_true_refreshes_deadline():
    node, clock = safety()
    node.localization_callback(Bool(data=True))
    first = node.last_localization_true_time
    clock.advance(.026)
    node.localization_callback(Bool(data=False))
    node.timer_callback()
    assert node.enabled and node.state_pub.values[-1] is True
    assert node.last_localization_true_time == first
    assert node.localization_valid is False  # retain truthful diagnostics
    node.localization_callback(Bool(data=True))
    assert node.last_localization_true_time == clock.now()
    assert node.last_automatic_stop is None


def test_false_heartbeats_and_fresh_odometry_cannot_extend_true_deadline():
    node, clock = safety()
    node.localization_callback(Bool(data=True))
    for _ in range(5):
        clock.advance(.05)
        refresh_safety_inputs(node)
        node.localization_callback(Bool(data=False))
        node.timer_callback()
        assert node.enabled  # exact 250ms boundary remains accepted
    clock.advance(.000000001)
    refresh_safety_inputs(node)
    node.localization_callback(Bool(data=False))
    assert not node.enabled
    assert node.last_automatic_stop['reason'] == 'localization valid-state timeout'
    assert node.speed_pub.values[-1] == node.steering_pub.values[-1] == 0
    node.localization_callback(Bool(data=True))
    node.timer_callback()
    assert not node.enabled  # recovery does not re-enable
    assert node.speed_pub.values[-1] == 0


def test_missing_status_and_late_true_before_timer_cannot_hide_outage():
    node, clock = safety()
    node.localization_callback(Bool(data=True))
    clock.advance(.251)
    refresh_safety_inputs(node)
    assert node.state_is_fresh() == (False, 'localization valid-state timeout')
    node.localization_callback(Bool(data=True))
    assert not node.enabled
    assert node.last_automatic_stop['reason'] == 'localization valid-state timeout'
    assert node.last_localization_true_time == clock.now()


def test_nonlocalization_fault_still_stops_inside_grace():
    node, clock = safety()
    node.localization_callback(Bool(data=True))
    clock.advance(.026)
    node.localization_callback(Bool(data=False))
    node.feedback_valid_callback(Bool(data=False))
    assert not node.enabled
    assert node.last_automatic_stop['reason'] == 'measured steering feedback invalid'
    assert node.speed_pub.values[-1] == 0


def test_silence_expires_via_timer_and_bad_odometry_still_stops_immediately():
    node, clock = safety()
    node.localization_callback(Bool(data=True))
    clock.advance(.251)
    refresh_safety_inputs(node)
    node.timer_callback()
    assert not node.enabled
    assert node.last_automatic_stop['reason'] == 'localization valid-state timeout'
    node, clock = safety()
    node.localization_callback(Bool(data=True))
    node.odom_callback(Odometry())  # invalid frame/reference/quaternion
    assert not node.enabled
    assert node.last_automatic_stop['reason'] == 'invalid vehicle odometry frame/timestamp/values'


def pursuit():
    clock = Clock()
    node = NS(get_clock=lambda: clock, get_logger=Mock(),
        session=NS(fault=None, origin=None, closed=False), path_frame='mocap_world', expected_child='rear_axle',
        pose_fault=None, goal_reached=False, stop_reason=None,
        error_tracker=None, error_path=None, tracking_errors=None, error_preview_distance=.5, max_pose_age=.25,
        check_cached_pose_age=True,
        current_segment=0, have_projection=False,
        waypoints=[NS(x=0., y=0., yaw=0., speed=None),
                   NS(x=5., y=0., yaw=0., speed=None)], cumulative=[0., 5.],
        search_back=5, search_ahead=120, max_cte=.3, max_start_distance=.3,
        max_start_heading=.26, max_tracking_heading=1.04, end_overshoot=.1,
        goal_tolerance=.15, wheelbase=.51, steering_sign=-1., max_steer=.52,
        lookahead_base=.8, lookahead_gain=1., min_lookahead=.8, max_lookahead=1.6,
        fixed_speed_mode=True, target_speed=.15, max_speed=.25,
        localization_valid=False, last_localization_time=None, last_localization_true_time=None,
        localization_valid_timeout=.25, require_localization=True, pose_timeout=.25,
        require_safety=True, safety_enabled=True, output_enabled=True)
    for name in ('raw_speed_pub', 'raw_steering_pub', 'valid_pub', 'cte_pub',
                 'remaining_pub', 'goal_reached_pub', 'heading_error_pub', 'preview_error_pub'):
        setattr(node, name, Sink())
    node.publish_target = lambda target: None
    bind(node, PurePursuitController, ('control_loop', 'closest_projection', 'desired_speed',
         '_fresh', 'publish_zero', 'localization_callback', 'odom_callback', 'transform_steering'))
    refresh_pursuit_pose(node)
    return node, clock


def refresh_pursuit_pose(node):
    odom = Odometry()
    odom.header.frame_id = node.path_frame
    odom.header.stamp = node.get_clock().now().to_msg()
    odom.child_frame_id = 'rear_axle'
    odom.pose.pose.orientation.w = 1.
    odom.twist.twist.linear.x = .3
    node.current_odom = odom
    node.last_pose_receive_time = node.last_safety_time = node.get_clock().now()
    node.last_stamp_ns = node.get_clock().now().nanoseconds


def test_pursuit_short_false_keeps_pose_and_controller_validity():
    node, clock = pursuit()
    node.localization_callback(Bool(data=True))
    original = node.current_odom
    clock.advance(.026)
    node.localization_callback(Bool(data=False))
    assert node.current_odom is original and node.pose_fault is None
    node.control_loop()
    assert node.valid_pub.values[-1] is True
    assert node.raw_speed_pub.values[-1] > 0


def test_pursuit_continuous_false_stops_with_fresh_other_inputs():
    node, clock = pursuit()
    node.localization_callback(Bool(data=True))
    clock.advance(.251)
    refresh_pursuit_pose(node)
    node.localization_callback(Bool(data=False))
    node.control_loop()
    assert node.reason == 'localization valid-state timeout'
    assert node.raw_speed_pub.values[-1] == node.raw_steering_pub.values[-1] == 0
    assert node.valid_pub.values[-1] is False


def test_pursuit_no_true_and_bad_pose_are_not_hidden_by_grace():
    node, clock = pursuit()
    node.localization_callback(Bool(data=False))
    node.control_loop()
    assert node.reason == 'no valid localization received'
    node.localization_callback(Bool(data=True))
    bad = Odometry()
    bad.header.frame_id = 'wrong_frame'
    node.odom_callback(bad)
    assert node.current_odom is None
    assert node.valid_pub.values[-1] is False


@pytest.mark.parametrize('check_cached_pose_age', [False, True])
def test_pursuit_pose_timeout_remains_independent_of_true_deadline(check_cached_pose_age):
    node, clock = pursuit()
    node.check_cached_pose_age = check_cached_pose_age
    node.localization_callback(Bool(data=True))
    clock.advance(.251)
    node.localization_callback(Bool(data=True))
    node.control_loop()
    assert node.reason == 'odometry receive timeout'
    assert node.raw_speed_pub.values[-1] == 0


@pytest.mark.parametrize('check_cached_pose_age, reason', [
    (False, 'ready_to_enable'), (True, 'odometry source timestamp timeout'),
])
def test_held_pose_age_check_with_fresh_heartbeats(check_cached_pose_age, reason):
    node, clock = pursuit()
    node.check_cached_pose_age = check_cached_pose_age
    node.pose_timeout = 2.5
    node.localization_valid_timeout = 2.5
    node.max_pose_age = .70
    node.safety_enabled = False
    node.localization_callback(Bool(data=True))
    clock.advance(.75)
    node.last_safety_time = clock.now()
    node.localization_callback(Bool(data=False))
    node.control_loop()
    assert node.reason == reason
    assert node.raw_speed_pub.values[-1] == 0
    assert node.valid_pub.values[-1] is (not check_cached_pose_age)


def test_delay_age_budget_does_not_extend_safety_heartbeat_deadline():
    node, clock = pursuit()
    node.max_pose_age = .75
    node.localization_callback(Bool(data=True))
    clock.advance(.251)
    # Delayed pose is within age budget; receive/localization are fresh.
    node.last_pose_receive_time = clock.now()
    node.localization_callback(Bool(data=True))
    node.control_loop()
    assert node.reason == 'safety heartbeat timeout'
    assert node.valid_pub.values[-1] is False
