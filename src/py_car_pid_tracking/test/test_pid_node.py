import math
import time

from nav_msgs.msg import Odometry
import pytest
import rclpy
from std_msgs.msg import Bool

from py_car_pid_tracking.pid_node import PidTrackingNode


class Sink:
    def __init__(self):
        self.values = []

    def publish(self, message):
        self.values.append(message)


@pytest.fixture
def node(tmp_path):
    path = tmp_path/'path.yaml'
    path.write_text('frame_id: mocap_world\nwaypoints:\n'
                    '  - {x: 0.0, y: 0.0}\n  - {x: 4.0, y: 0.0}\n')
    rclpy.init(args=['--ros-args', '-p', f'path_file:={path}'])
    value = PidTrackingNode()
    for name in ['steering_pub', 'speed_pub', 'valid_pub', 'state_pub', 'physical_pub', 'goal_pub']:
        setattr(value, name, Sink())
    yield value
    value.destroy_node()
    rclpy.shutdown()


def pose(node, x=0.0, y=0.1, yaw=0.1):
    message = Odometry()
    message.header.frame_id = 'mocap_world'
    message.header.stamp = node.get_clock().now().to_msg()
    message.child_frame_id = 'rear_axle'
    message.pose.pose.position.x = float(x)
    message.pose.pose.position.y = float(y)
    message.pose.pose.orientation.z = math.sin(yaw / 2)
    message.pose.pose.orientation.w = math.cos(yaw / 2)
    return message


def test_preview_publishes_two_states_but_zero_motion(node):
    node.odom_callback(pose(node))
    node.valid_callback(Bool(data=True))
    node.control_loop()
    assert node.state_pub.values[-1].data == pytest.approx([0.1 + 0.5 * math.sin(0.1), 0.1])
    assert len(node.state_pub.values[-1].data) == 2
    assert node.physical_pub.values[-1].data < 0
    assert node.steering_pub.values[-1].data == 0
    assert node.speed_pub.values[-1].data == 0
    assert not node.valid_pub.values[-1].data


def test_duplicate_pose_cannot_refresh_controller(node):
    message = pose(node)
    node.odom_callback(message)
    node.odom_callback(message)
    assert not node.inputs_ready(time.monotonic())[0]
    assert 'duplicate' in node.pose_fault


def test_wrong_frame_rejected(node):
    message = pose(node)
    message.header.frame_id = 'camera_init'
    node.odom_callback(message)
    assert 'frame mismatch' in node.pose_fault


def test_stale_source_stamp_rejected_even_with_fresh_receive(node):
    node.odom_callback(pose(node))
    node.valid_callback(Bool(data=True))
    node.last_source_stamp -= int(0.3 * 1e9)
    assert not node.inputs_ready(time.monotonic())[0]


def test_localization_heartbeat_required(node):
    node.odom_callback(pose(node))
    node.valid_callback(Bool(data=True))
    node.last_valid_time -= 1.0
    node.control_loop()
    assert not node.valid_pub.values[-1].data
    assert node.speed_pub.values[-1].data == 0


def test_nonfinite_pose_and_zero_quaternion_rejected(node):
    message = pose(node)
    message.pose.pose.position.x = float('nan')
    node.odom_callback(message)
    assert node.current_pose is None
    message = pose(node, yaw=0.0)
    message.pose.pose.orientation.w = 0.0
    node.odom_callback(message)
    assert node.current_pose is None


def test_first_pose_without_validity_stays_zero(node):
    node.odom_callback(pose(node))
    node.control_loop()
    assert node.speed_pub.values[-1].data == 0
    assert not node.valid_pub.values[-1].data


def test_command_sign_adapter_is_applied_once_without_real_publishers(node):
    node.output_enabled = True
    node.odom_callback(pose(node, y=0.1, yaw=0.0))
    node.valid_callback(Bool(data=True))
    node.control_loop()
    physical = node.physical_pub.values[-1].data
    assert physical < 0  # physical right turn for a car left of the path
    assert node.steering_pub.values[-1].data == pytest.approx(-physical)
    assert node.speed_pub.values[-1].data == pytest.approx(0.15)


def test_endpoint_fault_removes_run_gate_without_real_publishers(node):
    node.output_enabled = True
    node.odom_callback(pose(node, x=4.1, y=0.2, yaw=0.0))
    node.valid_callback(Bool(data=True))
    node.control_loop()
    assert node.reason == 'path_end_passed'
    assert node.speed_pub.values[-1].data == 0
    assert not node.valid_pub.values[-1].data


def test_deliberate_delay_age_budget_does_not_extend_receive_watchdog(node):
    node.max_pose_age = 0.65
    message = pose(node)
    stamp = node.get_clock().now().nanoseconds - 400_000_000
    message.header.stamp.sec = stamp // 10**9
    message.header.stamp.nanosec = stamp % 10**9
    node.odom_callback(message)
    node.valid_callback(Bool(data=True))
    assert node.inputs_ready(time.monotonic())[0]
    node.last_pose_time -= 0.3
    assert not node.inputs_ready(time.monotonic())[0]


def test_delayed_state_still_has_a_finite_source_age_budget(node):
    node.max_pose_age = 0.65
    node.check_cached_pose_age = False
    message = pose(node)
    stamp = node.get_clock().now().nanoseconds - 800_000_000
    message.header.stamp.sec = stamp // 10**9
    message.header.stamp.nanosec = stamp % 10**9
    node.odom_callback(message)
    assert node.current_pose is None


def test_delayed_cache_does_not_override_receive_watchdog(node):
    node.max_pose_age = 0.8
    node.pose_timeout = 2.5
    node.check_cached_pose_age = False
    node.odom_callback(pose(node))
    node.valid_callback(Bool(data=True))
    node.last_source_stamp -= 900_000_000
    assert node.inputs_ready(time.monotonic()) == (True, 'ready')
    node.last_pose_time -= 2.6
    assert node.inputs_ready(time.monotonic()) == (False, 'odometry receive timeout')


@pytest.mark.parametrize('x, yaw, reason, valid', [
    (0.0, 0.0, 'ready_to_enable', True),
    (0.35, 0.0, 'start position/heading is not aligned', False),
    (0.0, 0.3, 'start position/heading is not aligned', False),
])
def test_delayed_pid_emits_zero_before_enable(node, x, yaw, reason, valid):
    node.require_safety_enabled = True
    node.output_enabled = True
    node.max_start_distance = 0.3
    node.max_start_heading_error = math.radians(15)
    node.safety_callback(Bool(data=False))
    node.odom_callback(pose(node, x=x, y=0.0, yaw=yaw))
    node.valid_callback(Bool(data=True))
    node.control_loop()
    assert node.reason == reason
    assert node.valid_pub.values[-1].data is valid
    assert node.speed_pub.values[-1].data == 0
    assert node.steering_pub.values[-1].data == 0


def test_delayed_pid_disables_commands_when_safety_heartbeat_expires(node):
    node.require_safety_enabled = True
    node.output_enabled = True
    node.safety_callback(Bool(data=True))
    node.last_safety_time -= 1.0
    node.odom_callback(pose(node))
    node.valid_callback(Bool(data=True))
    node.control_loop()
    assert node.reason == 'safety heartbeat timeout'
    assert not node.valid_pub.values[-1].data
    assert node.speed_pub.values[-1].data == 0
    assert node.steering_pub.values[-1].data == 0


def test_delayed_pid_keeps_reporting_goal_and_zero_after_pose_loss(node):
    node.require_safety_enabled = True
    node.output_enabled = True
    node.safety_callback(Bool(data=True))
    node.odom_callback(pose(node, x=3.92, y=0.0, yaw=0.0))
    node.valid_callback(Bool(data=True))
    node.control_loop()
    node.current_pose = None
    node.control_loop()
    assert node.reason == 'goal_reached'
    assert [msg.data for msg in node.goal_pub.values] == [True, True]
    assert [msg.data for msg in node.valid_pub.values] == [False, False]
    assert [msg.data for msg in node.speed_pub.values] == [0.0, 0.0]
    assert [msg.data for msg in node.steering_pub.values] == [0.0, 0.0]


def test_intentional_hold_requires_a_live_relay_heartbeat(node):
    node.max_pose_age = 0.65
    node.allow_state_hold = True
    message = pose(node)
    stamp = node.get_clock().now().nanoseconds - 400_000_000
    message.header.stamp.sec = stamp // 10**9
    message.header.stamp.nanosec = stamp % 10**9
    node.odom_callback(message)
    node.valid_callback(Bool(data=True))
    node.last_pose_time -= 0.3
    assert node.inputs_ready(time.monotonic())[0]
    node.last_valid_time -= 0.3
    assert not node.inputs_ready(time.monotonic())[0]


def test_short_false_preserves_ready_state_without_refreshing_true(node, monkeypatch):
    clock = [10.0]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    node.odom_callback(pose(node))
    node.valid_callback(Bool(data=True))
    clock[0] += .026
    node.valid_callback(Bool(data=False))
    assert node.last_valid_true_time == 10.0
    assert node.inputs_ready(clock[0]) == (True, 'ready')
    node.valid_callback(Bool(data=True))
    assert node.last_valid_true_time == clock[0]


def test_repeated_false_cannot_keep_pid_ready_after_true_timeout(node, monkeypatch):
    clock = [10.0]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    node.odom_callback(pose(node))
    node.valid_callback(Bool(data=True))
    for current in [10.1, 10.2, 10.249]:
        clock[0] = current
        node.last_pose_time = current
        node.valid_callback(Bool(data=False))
        assert node.inputs_ready(current)[0]
    clock[0] = 10.251
    node.last_pose_time = clock[0]
    node.valid_callback(Bool(data=False))
    assert node.inputs_ready(clock[0]) == (False, 'localization valid-state timeout')
    node.control_loop()
    assert node.speed_pub.values[-1].data == 0
    assert node.valid_pub.values[-1].data is False


def test_false_before_first_true_cannot_initialize_pid(node):
    node.odom_callback(pose(node))
    node.valid_callback(Bool(data=False))
    assert node.last_valid_true_time is None
    assert node.inputs_ready(time.monotonic()) == (False, 'no valid localization received')
