import time
from dataclasses import replace
from types import SimpleNamespace

from nav_msgs.msg import Odometry
import pytest
import rclpy
from rclpy.time import Time
from std_msgs.msg import Bool, Float32

from vehicle_delay.delay_node import VehicleDelayNode
from vehicle_delay import delay_node


class Sink:
    def __init__(self):
        self.values=[]

    def publish(self,message):
        self.values.append(message)


@pytest.fixture
def node():
    rclpy.init(args=['--ros-args','-p','state_lower_steps:=2','-p','state_upper_steps:=2',
                    '-p','control_lower_steps:=2','-p','control_upper_steps:=2'])
    value=VehicleDelayNode()
    for name in ['odom_pub','speed_pub','state_valid_pub','steering_pub','throttle_pub','status_pub']:
        setattr(value,name,Sink())
    yield value
    value.destroy_node()
    rclpy.shutdown()


def state(node,x=0.0):
    message=Odometry()
    message.header.stamp=node.get_clock().now().to_msg()
    message.header.frame_id='mocap_world'
    message.child_frame_id='rear_axle'
    message.pose.pose.position.x=float(x)
    message.pose.pose.orientation.w=1.0
    message.twist.twist.linear.x=0.15
    return message


def feed(node,index=0,steering=0.1):
    message=state(node,index*0.01)
    node.state_callback(message)
    for callback in [node.localization_callback,node.controller_callback,node.safety_callback]:
        callback(Bool(data=True))
    node.steering_callback(Float32(data=steering))
    node.throttle_callback(Float32(data=0.15))
    return message


def warm(node,steering=0.1):
    for i in range(6):
        feed(node,i,steering)
        node.tick()


def test_original_header_and_values_survive_state_delay(node):
    originals=[]
    for i in range(3):
        originals.append(feed(node,i))
        node.tick()
    result=node.odom_pub.values[-1]
    assert result.header == originals[0].header
    assert result.pose.pose.position.x == originals[0].pose.pose.position.x
    assert node.state_valid_pub.values[-1].data


def test_selected_sample_is_not_republished_with_a_new_timestamp(node):
    node.state_callback(state(node))
    node.localization_callback(Bool(data=True))
    for _ in range(7):
        node.tick()
    assert len(node.odom_pub.values) == 1
    assert node.state_valid_pub.values[-1].data


def test_frozen_raw_source_invalidates_and_cancels(node):
    warm(node)
    message=state(node)
    node.state_callback(message)
    node.state_callback(message)
    assert not node.state_valid_pub.values[-1].data
    assert node.latest_state is None
    assert node.throttle_pub.values[-1].data == 0


@pytest.mark.parametrize('callback,message',[
    ('emergency_callback',Bool(data=True)),('goal_callback',Bool(data=True)),
    ('controller_callback',Bool(data=False)),('safety_callback',Bool(data=False)),
    ('throttle_callback',Float32(data=0.0)),
])
def test_stop_and_fault_signals_bypass_delay(node,callback,message):
    warm(node)
    assert node.command.ready
    getattr(node,callback)(message)
    assert not node.command.ready
    assert node.steering_pub.values[-1].data == 0
    assert node.throttle_pub.values[-1].data == 0


def test_brief_localization_loss_pauses_outputs_without_clearing_delay_history(node):
    warm(node,steering=0.4)
    state_clock=node.state_line.clock
    command_clock=node.command.line.clock
    node.localization_callback(Bool(data=False))
    node.tick()
    assert not node.state_valid_pub.values[-1].data
    assert node.steering_pub.values[-1].data == 0
    assert node.throttle_pub.values[-1].data == 0
    assert node.state_line.clock == state_clock
    assert node.command.line.clock == command_clock
    assert node.command.ready

    node.localization_callback(Bool(data=True))
    feed(node,100,steering=0.02)
    node.tick()
    assert node.state_valid_pub.values[-1].data
    assert node.command.line.clock == command_clock+1
    assert node.steering_pub.values[-1].data == pytest.approx(0.4)


def test_recovery_rejects_commands_older_than_delay_age_budget(node):
    warm(node,steering=0.4)
    node.localization_callback(Bool(data=False))
    node.localization_callback(Bool(data=True))
    buffer=node.command.line.buffer.buffer
    for index,sample in enumerate(buffer):
        if sample is not None:
            buffer[index]=replace(sample,captured_at=time.monotonic()-node.max_command_age-1.0)
    feed(node,100,steering=0.02)
    node.tick()
    assert not node.command.ready
    assert node.steering_pub.values[-1].data == 0
    assert node.throttle_pub.values[-1].data == 0


def test_prolonged_localization_loss_clears_old_commands(node):
    warm(node,steering=0.4)
    node.localization_callback(Bool(data=False))
    node.localization_invalid_since -= node.timeout+0.01
    node.tick()
    assert node.state_line.clock == 0
    assert node.command.line.clock == 0
    assert not node.command.ready
    assert node.throttle_pub.values[-1].data == 0

    node.localization_callback(Bool(data=True))
    start=len(node.steering_pub.values)
    warm(node,steering=0.02)
    assert all(abs(v.data) < 0.021 for v in node.steering_pub.values[start:])


def test_recovery_waits_for_new_state_and_then_times_out(node):
    warm(node,steering=0.4)
    node.localization_callback(Bool(data=False))
    node.localization_callback(Bool(data=True))
    node.tick()
    assert node.command.ready
    assert node.throttle_pub.values[-1].data == 0
    node.localization_recovered_at -= node.timeout+0.01
    node.tick()
    assert not node.command.ready
    assert node.throttle_pub.values[-1].data == 0


def test_canceled_turn_is_not_replayed_after_goal_reset(node):
    warm(node,steering=0.4)
    node.goal_callback(Bool(data=True))
    node.goal_callback(Bool(data=False))
    start=len(node.steering_pub.values)
    warm(node,steering=0.02)
    assert all(abs(v.data) < 0.021 for v in node.steering_pub.values[start:])


def test_raw_timeout_is_not_hidden_by_a_full_delay_buffer(node):
    warm(node)
    node.last_state_receive -= 1.0
    node.tick()
    assert not node.state_ready
    assert node.throttle_pub.values[-1].data == 0


def test_late_timer_does_not_burst_old_commands(node):
    warm(node)
    node.last_tick=time.monotonic()-1.0
    node.tick()
    assert node.latest_state is None
    assert not node.command.ready


def test_nonfinite_command_stops_without_real_publishers(node):
    warm(node)
    node.steering_callback(Float32(data=float('nan')))
    assert node.throttle_pub.values[-1].data == 0


@pytest.mark.parametrize('parameter,value',[
    ('state_output_topic','vehicle/odometry'),
    ('speed_output_topic','delay/vehicle/odometry'),
])
def test_resolved_topic_aliases_cannot_create_feedback_loops(parameter,value):
    rclpy.init(args=['--ros-args','-p',f'{parameter}:={value}'])
    try:
        with pytest.raises(ValueError,match='feedback loops'):
            VehicleDelayNode()
    finally:
        rclpy.shutdown()


@pytest.fixture
def moving_with_hold(monkeypatch):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(delay_node, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    rclpy.init(args=['--ros-args', '-p', 'odom_hold_timeout:=0.25',
                    '-p', 'state_lower_steps:=8', '-p', 'state_upper_steps:=9',
                    '-p', 'control_lower_steps:=8', '-p', 'control_upper_steps:=9'])
    tracker = VehicleDelayNode()
    tracker.get_clock = lambda: SimpleNamespace(
        now=lambda: Time(nanoseconds=round(clock.now * 1e9)))
    for name in ('odom_pub', 'speed_pub', 'state_valid_pub', 'steering_pub',
                 'throttle_pub', 'status_pub'):
        setattr(tracker, name, Sink())
    try:
        for index in range(24):
            clock.now += .05
            feed(tracker, index, steering=.17)
            tracker.tick()
        assert tracker.throttle_pub.values[-1].data == pytest.approx(.15)
        yield tracker, clock
    finally:
        tracker.destroy_node()
        rclpy.shutdown()


def live_commands(tracker, steering=.3, throttle=.15):
    tracker.controller_callback(Bool(data=True))
    tracker.safety_callback(Bool(data=True))
    tracker.steering_callback(Float32(data=steering))
    tracker.throttle_callback(Float32(data=throttle))


def test_short_gap_holds_executed_pair_without_refilling_both_queues(moving_with_hold):
    tracker, clock = moving_with_hold
    count = len(tracker.odom_pub.values)
    start = len(tracker.throttle_pub.values)
    steering_at_gap = tracker.steering_pub.values[-1].data
    clock.now += .05
    tracker.localization_callback(Bool(data=False))
    tracker.tick()
    assert tracker.steering_pub.values[-1].data == steering_at_gap
    assert not tracker.state_valid_pub.values[-1].data
    clock.now += .05
    live_commands(tracker)
    tracker.tick()
    assert len(tracker.odom_pub.values) == count
    assert tracker.hold_started is not None
    clock.now += .05
    tracker.localization_callback(Bool(data=True))
    for index in range(12):
        feed(tracker, 60 + index, steering=.3)
        tracker.tick()
        clock.now += .05
    assert tracker.hold_started is None
    assert len(tracker.odom_pub.values) > count
    assert tracker.steering_pub.values[-1].data == pytest.approx(.3)
    assert all(msg.data == pytest.approx(.15) for msg in tracker.throttle_pub.values[start:])


def test_repeated_invalid_flags_cannot_renew_hold(moving_with_hold):
    tracker, clock = moving_with_hold
    clock.now += .03
    tracker.localization_callback(Bool(data=False))
    original = tracker.hold_started
    assert original is not None
    for _ in range(6):
        clock.now += .05
        live_commands(tracker)
        tracker.localization_callback(Bool(data=False))
        tracker.tick()
    assert tracker.hold_started is None
    assert tracker.last_executed is None
    assert not tracker.command.ready
    assert tracker.throttle_pub.values[-1].data == 0.


@pytest.mark.parametrize('callback,message', [
    ('emergency_callback', Bool(data=True)),
    ('goal_callback', Bool(data=True)),
    ('safety_callback', Bool(data=False)),
    ('controller_callback', Bool(data=False)),
    ('throttle_callback', Float32(data=0.)),
    ('steering_callback', Float32(data=float('nan'))),
])
def test_hard_stop_immediately_cancels_active_hold(moving_with_hold, callback, message):
    tracker, clock = moving_with_hold
    clock.now += .05
    tracker.localization_callback(Bool(data=False))
    assert tracker.hold_started is not None
    getattr(tracker, callback)(message)
    assert tracker.hold_started is None
    assert tracker.last_executed is None
    assert tracker.steering_pub.values[-1].data == 0.
    assert tracker.throttle_pub.values[-1].data == 0.


def test_expired_safety_heartbeat_cancels_hold(moving_with_hold):
    tracker, clock = moving_with_hold
    clock.now += .05
    tracker.localization_callback(Bool(data=False))
    assert tracker.hold_started is not None
    tracker.flag_times['safety'] = clock.now - tracker.timeout - .01
    tracker.tick()
    assert tracker.throttle_pub.values[-1].data == 0.
    assert tracker.hold_started is None


def test_malformed_odometry_ends_hold_even_when_localization_false(moving_with_hold):
    tracker, clock = moving_with_hold
    clock.now += .05
    tracker.localization_callback(Bool(data=False))
    assert tracker.hold_started is not None
    message = state(tracker)
    message.twist.twist.linear.y = float('nan')
    tracker.state_callback(message)
    assert tracker.throttle_pub.values[-1].data == 0.
    assert tracker.hold_started is None


def test_invalidity_callback_cannot_bypass_overdue_relay_timer(moving_with_hold):
    tracker, clock = moving_with_hold
    tracker.last_tick = clock.now - tracker.params['max_timer_gap'] - .01
    tracker.localization_callback(Bool(data=False))
    assert tracker.throttle_pub.values[-1].data == 0.
    assert tracker.hold_started is None


def test_throttle_cannot_rise_during_hold_after_positive_reduction(moving_with_hold):
    tracker, clock = moving_with_hold
    clock.now += .05
    tracker.localization_callback(Bool(data=False))
    assert tracker.hold_started is not None
    clock.now += .05
    live_commands(tracker, throttle=.10)
    tracker.tick()
    assert tracker.throttle_pub.values[-1].data == pytest.approx(.10)
    clock.now += .05
    live_commands(tracker, throttle=.15)
    tracker.tick()
    assert tracker.throttle_pub.values[-1].data == pytest.approx(.10)


def test_recent_accepted_pose_required_to_hold_when_stream_goes_silent(moving_with_hold):
    tracker, clock = moving_with_hold
    for _ in range(6):
        clock.now += .05
        live_commands(tracker)
        tracker.tick()
    assert tracker.throttle_pub.values[-1].data == pytest.approx(.15)
    assert tracker.hold_started is not None
    assert not tracker.state_valid_pub.values[-1].data
    for _ in range(5):
        clock.now += .05
        live_commands(tracker)
        tracker.tick()
    assert tracker.throttle_pub.values[-1].data == 0.
    assert tracker.hold_started is None
