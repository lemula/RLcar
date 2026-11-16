"""First automatic stop cause must survive later disabled-state faults."""
from types import SimpleNamespace
from unittest.mock import Mock

from std_msgs.msg import Bool
from truck_path_tracking.safety_supervisor import SafetySupervisor


def test_first_active_stop_is_retained_and_output_stops_immediately():
    node = SimpleNamespace(
        enabled=True, last_automatic_stop=None, measured_speed=.4,
        localization_valid=True, feedback_valid=True, connected=True,
        require_feedback=True,
        controller_valid=True, immediate_stop=Mock(), get_logger=Mock(),
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=123)))
    node.trip = lambda reason: SafetySupervisor.trip(node, reason)
    SafetySupervisor.feedback_valid_callback(node, Bool(data=False))
    assert not node.enabled
    assert node.last_automatic_stop['reason'] == 'measured steering feedback invalid'
    assert node.last_automatic_stop['ros_time_ns'] == 123
    assert node.last_automatic_stop['feedback_valid'] is False
    node.trip('later disabled controller state')
    assert node.last_automatic_stop['reason'] == 'measured steering feedback invalid'
    assert node.immediate_stop.call_count == 2
    node.get_logger().error.assert_called_once()
    node.enabled = True
    node.trip('STM32 disconnected')
    assert node.last_automatic_stop['reason'] == 'STM32 disconnected'
