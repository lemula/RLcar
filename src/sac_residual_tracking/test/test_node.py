import json
import math
import time

from nav_msgs.msg import Odometry
import pytest
import rclpy
from std_msgs.msg import Bool, Float32
from std_srvs.srv import Trigger
from sac_residual_tracking.history_target.observations import ObservationHistory
from sac_residual_tracking.node import SacTrackingNode


class Sink:
    def __init__(self): self.values = []
    def publish(self, message): self.values.append(message)


class Policy:
    def __init__(self): self.history = ObservationHistory(24)
    def reset(self): self.history.reset()
    def observe(self, heading, preview, curvature, sent_command_rad,
                previous_residual_rad, speed, yaw_rate, base_command_rad):
        return self.history.step(
            heading_error_rad=heading, preview_error_m=preview,
            reference_curvature_per_m=curvature, sent_control_rad=sent_command_rad,
            previous_residual_rad=previous_residual_rad, speed_mps=speed,
            yaw_rate_radps=yaw_rate, base_command_rad=base_command_rad)
    def act(self, obs): return 2.


@pytest.fixture
def node(tmp_path):
    p = tmp_path/'path.yaml'
    p.write_text('frame_id: mocap_world\nwaypoints:\n - {x: 0., y: 0.}\n - {x: 4., y: 0.}\n')
    rclpy.init(args=['--ros-args', '-p', 'path_file:='+str(p)])
    n = SacTrackingNode()
    for name in ['steering_pub','speed_pub','valid_pub','state_pub','preview_pub','heading_pub',
                 'physical_pub','goal_pub','rl_status_pub','observation_pub','residual_pub']:
        setattr(n, name, Sink())
    yield n
    n.destroy_node()
    rclpy.shutdown()


def feed(n, x=0., y=.1):
    m = Odometry()
    m.header.frame_id = 'mocap_world'
    m.child_frame_id = 'rear_axle'
    m.header.stamp = n.get_clock().now().to_msg()
    m.pose.pose.position.x, m.pose.pose.position.y = x, y
    m.pose.pose.orientation.w = 1.
    n.odom_callback(m)
    n.valid_callback(Bool(data=True))
    n.last_control_time = None


def enable_fake(n):
    n.compensation_enabled = True
    n.policy = Policy()
    n.output_enabled = True
    n.command_callback(Float32(data=0.))


def test_default_is_pid_preview_with_zero_motion_and_no_torch_required(node):
    feed(node)
    node.control_loop()
    assert node.physical_pub.values[-1].data < 0
    assert node.speed_pub.values[-1].data == 0
    assert not node.valid_pub.values[-1].data
    assert not node.compensation_enabled and node.policy is None


def test_residual_added_before_single_sign_adapter(node):
    enable_fake(node); feed(node)
    node.control_loop()
    assert node.last_fused_deg == pytest.approx(node.last_base_deg+.1)
    assert node.steering_pub.values[-1].data == pytest.approx(-math.radians(node.last_fused_deg))
    assert node.last_observation.shape == (264,)
    assert node.speed_pub.values[-1].data == pytest.approx(.15)


@pytest.mark.parametrize('fault',['missing_model','stale_command','invalid_command','pose_loss'])
def test_faults_remove_motion_and_validity(node, fault):
    enable_fake(node); feed(node)
    if fault == 'missing_model': node.policy = None
    if fault == 'stale_command': node.command_time -= 1
    if fault == 'invalid_command': node.command_callback(Float32(data=float('nan')))
    if fault == 'pose_loss': node.last_pose_time -= 1
    node.control_loop()
    assert node.speed_pub.values[-1].data == 0
    assert not node.valid_pub.values[-1].data
    assert node.residual_state.residual == 0


@pytest.mark.parametrize('fault', ['exception','nan','deadline'])
def test_inference_fault_latches_model_unavailable(node, fault):
    enable_fake(node); feed(node)
    def bad(obs):
        if fault == 'exception': raise RuntimeError('test model error')
        if fault == 'nan': return float('nan')
        time.sleep(.06)
        return 1.
    node.policy.act = bad
    node.control_loop()
    assert node.policy is None
    assert not node.valid_pub.values[-1].data
    assert node.speed_pub.values[-1].data == 0


def test_command_history_is_degrees_with_adapter_reversed(node):
    node.command_callback(Float32(data=-math.radians(3.)))
    assert node.command_deg == pytest.approx(3.)


def test_software_disable_and_path_reload_reset_history(node):
    enable_fake(node); feed(node); node.control_loop()
    assert node.residual_state.residual > 0
    node.safety_callback(Bool(data=True))
    assert not node.policy.history.history
    node.control_loop()
    node.safety_callback(Bool(data=False))
    assert not node.policy.history.history
    response = node.reload_path(Trigger.Request(), Trigger.Response())
    assert response.success and node.command_time is None


def test_goal_zero_overrides_residual(node):
    enable_fake(node); feed(node, x=4., y=0.)
    node.control_loop()
    assert node.tracker.goal_reached
    assert node.speed_pub.values[-1].data == 0
    assert node.steering_pub.values[-1].data == 0
    assert node.residual_state.residual == 0


def test_quaternion_norm_overflow_is_rejected(node):
    feed(node)
    m = Odometry()
    m.pose.pose.orientation.x = m.pose.pose.orientation.y = 1e308
    m.pose.pose.orientation.z = m.pose.pose.orientation.w = 1e308
    node.odom_callback(m)
    assert node.current_pose is None


def test_model_status_distinguishes_disabled_from_unavailable(node):
    node.publish_status()
    status = json.loads(node.rl_status_pub.values[-1].data)
    assert not status['compensation_enabled'] and not status['model_loaded']
    assert len(status['feature_order']) == 11 and status['observation_dim'] == 264
    assert status['model_backend'] == 'tensorrt'
