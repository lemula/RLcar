from types import SimpleNamespace as NS

import pytest

from state_receive import mocap_pose_adapter as module


@pytest.mark.parametrize('still_active', [False, True])
def test_receiver_shutdown_race_always_closes_socket(monkeypatch, still_active):
    events = []
    def publish(reason):
        raise module.RCLError('publisher context invalid')
    fake = NS(set_invalid=publish, close_receiver=lambda:events.append('closed'),
              destroy_node=lambda:events.append('destroyed'))
    monkeypatch.setattr(module,'MocapPoseAdapter',lambda:fake)
    monkeypatch.setattr(module.rclpy,'init',lambda **kwargs:None)
    monkeypatch.setattr(module.rclpy,'spin',lambda n:None)
    # First check enters publication; second distinguishes shutdown from a real error.
    sequence = iter([True, still_active, False])
    monkeypatch.setattr(module.rclpy,'ok',lambda:next(sequence))
    if still_active:
        with pytest.raises(module.RCLError):module.main([])
    else:
        module.main([])
    assert events == ['closed','destroyed']
