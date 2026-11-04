from types import SimpleNamespace as NS

import pytest

from py_car_pid_tracking import pid_node as module


@pytest.mark.parametrize('still_active', [False, True])
def test_pid_shutdown_race_does_not_skip_node_cleanup(monkeypatch, still_active):
    events = []
    def publish():
        raise module.RCLError('publisher context invalid')
    fake = NS(publish_zero=publish,destroy_node=lambda:events.append('destroyed'))
    monkeypatch.setattr(module,'PidTrackingNode',lambda:fake)
    monkeypatch.setattr(module.rclpy,'init',lambda **kwargs:None)
    monkeypatch.setattr(module.rclpy,'spin',lambda n:None)
    monkeypatch.setattr(module.rclpy,'ok',lambda:still_active)
    if still_active:
        with pytest.raises(module.RCLError):module.main([])
    else:
        module.main([])
    assert events == ['destroyed']
