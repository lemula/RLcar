import math

from nav_msgs.msg import Odometry
import pytest
import rclpy
from std_msgs.msg import Bool, Float32

from sac_residual_tracking.history_target.observations import ObservationHistory
from sac_residual_tracking.node import SacTrackingNode


class Sink:
    def __init__(self):
        self.values = []

    def publish(self, message):
        self.values.append(message)


class FakeHistoryPolicy:
    def __init__(self):
        self.history = ObservationHistory(24)

    def reset(self):
        self.history.reset()

    def observe(self, heading, preview, curvature, sent_command_rad,
                previous_residual_rad, speed, yaw_rate, base_command_rad):
        return self.history.step(
            heading_error_rad=heading, preview_error_m=preview,
            reference_curvature_per_m=curvature,
            sent_control_rad=sent_command_rad,
            previous_residual_rad=previous_residual_rad,
            speed_mps=speed, yaw_rate_radps=yaw_rate,
            base_command_rad=base_command_rad)

    def act(self, observation):
        assert observation.shape == (264,)
        return 10.0


@pytest.fixture
def node(tmp_path):
    path = tmp_path / 'path.yaml'
    path.write_text('frame_id: mocap_world\nwaypoints:\n - {x: 0., y: 0.}\n - {x: 4., y: 0.}\n')
    rclpy.init(args=['--ros-args', '-p', 'path_file:=' + str(path)])
    tracker = SacTrackingNode()
    for name in ['steering_pub', 'speed_pub', 'valid_pub', 'state_pub',
                 'preview_pub', 'heading_pub', 'physical_pub', 'goal_pub',
                 'rl_status_pub', 'observation_pub', 'residual_pub']:
        setattr(tracker, name, Sink())
    yield tracker
    tracker.destroy_node()
    rclpy.shutdown()


def feed(node, vx=.3, vy=.4, yaw_rate=.2):
    odom = Odometry()
    odom.header.frame_id = 'mocap_world'
    odom.child_frame_id = 'rear_axle'
    odom.header.stamp = node.get_clock().now().to_msg()
    odom.pose.pose.position.y = .03
    odom.pose.pose.orientation.w = 1.
    odom.twist.twist.linear.x = vx
    odom.twist.twist.linear.y = vy
    odom.twist.twist.angular.z = yaw_rate
    node.odom_callback(odom)
    node.valid_callback(Bool(data=True))
    node.last_control_time = None
    return odom


def test_history_target_has_normalized_264_input_and_bounded_steering(node):
    node.compensation_enabled = True
    node.policy = FakeHistoryPolicy()
    node.output_enabled = True
    node.command_callback(Float32(data=0.0))
    feed(node)
    node.control_loop()
    assert node.reason == 'tracking'
    assert node.last_observation.shape == (264,)
    frame = node.last_observation[-11:]
    assert frame[8] == pytest.approx(1.0)  # planar speed 0.5 m/s / 0.5
    assert frame[9] == pytest.approx(.4)  # yaw rate 0.2 rad/s / 0.5
    assert frame[10] == pytest.approx(math.radians(node.last_base_deg)/.4)
    assert node.residual_state.residual == pytest.approx(.1)
    assert node.last_fused_deg == pytest.approx(node.last_base_deg+.1)
    assert node.steering_pub.values[-1].data == pytest.approx(-math.radians(node.last_fused_deg))
    assert node.valid_pub.values[-1].data


def test_nonfinite_velocity_removes_motion_and_resets_history(node):
    node.compensation_enabled = True
    node.policy = FakeHistoryPolicy()
    node.output_enabled = True
    node.command_callback(Float32(data=0.0))
    feed(node)
    node.control_loop()
    feed(node, vx=float('nan'))
    assert node.current_pose is None
    assert node.pose_fault == 'non-finite SAC velocity'
    node.control_loop()
    assert node.speed_pub.values[-1].data == 0.
    assert not node.valid_pub.values[-1].data
    assert not node.policy.history.history


def test_disable_clears_previous_residual_and_history(node):
    node.compensation_enabled = True
    node.policy = FakeHistoryPolicy()
    node.output_enabled = True
    node.command_callback(Float32(data=0.0))
    feed(node)
    node.control_loop()
    assert node.residual_state.residual > 0
    node.safety_callback(Bool(data=True))
    assert node.residual_state.residual == 0
    assert not node.policy.history.history
