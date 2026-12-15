"""In-memory controller simulation without rclpy.init, sockets, services or serial."""
import json
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from std_msgs.msg import Bool, Float32

from eth_shadow.adapter import Shadow, Template, ROUTES
from eth_shadow.control import Loop
from eth_shadow.policy import Student, model_dir
from eth_shadow.tracker import Tracker
from vehicle_delay.core import CommandSession, DelaySpec
from truck_path_tracking.safety_supervisor import SafetySupervisor
from truck_path_tracking.longitudinal_control import fixed_throttle_for_target


class MemoryOnly:
    # Exercise the installed callback and decision code. All outputs are Python mocks.
    cycle = Tracker.cycle
    fresh = Tracker.fresh
    tick = Tracker.tick
    stop = Tracker.stop

    def __init__(self, path, bounds):
        self.model = Shadow(Template(path), Student(model_dir()))
        self.loop = Loop(self.model, bounds)
        self.fault = self.origin = None
        self.output_enabled = True
        self.checkpoint_sha = 'test'
        self.model_id = 'PP4'
        self.fixed = .15
        self.goal = False
        self.relay = bounds[3] > 0
        self.send = Mock()
        self.output = Mock()
        self.control_odom = Mock()
        self.actuators = {'steer': SimpleNamespace(topic_name='unused')}
        self.count_publishers = Mock(return_value=1)
        self.inputs = {}
        self.read_sample = Mock()

    def feed(self, k, enabled, command, wheel, x, y, yaw, v):
        stamp = 10**9 + 50000000*k
        now = stamp / 1e9
        for key, val in dict(enabled=enabled, software=False, relay_ok=True).items():
            self.inputs[key] = (now, Bool(data=val))
        self.inputs['sent'] = (now, Float32(data=float(command)))
        self.inputs['odom'] = (now, k)
        self.read_sample.return_value = (stamp, x, y, yaw, v, 0., v*math.tan(wheel)/.51, wheel)
        self.tick()
        return json.loads(self.output.publish.call_args[0][0].data)


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('bounds', [(0,0,0,0), (4,8,4,8), (8,9,8,9), (15,15,15,15)])
def test_memory_closed_loop(monkeypatch, route, bounds):
    clock = SimpleNamespace(now=1.)
    monkeypatch.setattr('eth_shadow.tracker.time', SimpleNamespace(monotonic=lambda:clock.now))
    n = MemoryOnly(route, bounds)
    q = CommandSession(DelaySpec(*bounds[2:], seed_scale=2000))
    x = y = yaw = v = angle = wheel = 0.
    for k in range(85):
        clock.now = 1. + k*.05
        enabled = k >= 20
        data = n.feed(k, enabled, angle, wheel, x, y, yaw, v)
        assert not n.fault, data
        if not enabled:
            assert data['reason'] in ('ready_to_enable', 'observation_warmup')
            assert not n.send.call_args[0] or n.send.call_args[0] == (False,)
            continue
        ok, steer, speed = n.send.call_args[0]
        assert ok and speed == .15 and abs(steer) <= math.radians(20.)
        assert data['reason'] == 'tracking'
        assert data['raw'][8] == pytest.approx(-math.degrees(angle), abs=1e-5)
        assert bounds[0] <= data['state_steps'] <= bounds[1]
        # Approximate 50 Hz supervisor rate limit over one model period.
        angle = SafetySupervisor.rate_limit(angle, steer, .4*.05)
        throttle = fixed_throttle_for_target(speed, .15, .02, .20)
        assert throttle == .15
        applied = q.step(angle, throttle, clock.now, True)[0] if n.relay else angle
        wheel = -applied
        v = .15
        x += .05*v*math.cos(yaw)
        y += .05*v*math.sin(yaw)
        yaw += .05*v*math.tan(wheel)/.51
    # Software emergency stop and stale command cancellation. No actual service call.
    n.inputs['software'] = (clock.now, Bool(data=True))
    n.tick()
    assert n.fault == 'emergency stop latched'
    n.send.assert_called_with()
    assert not n.loop.model.history
    assert q.step(angle, .15, clock.now, False) == (0., 0.)
    n.inputs['software'] = (clock.now, Bool(data=False))
    n.tick()
    n.send.assert_called_with()
    assert n.fault


@pytest.mark.parametrize('failure', ['duplicate', 'stale', 'invalid_feedback', 'nonfinite', 'slow'])
def test_fail_closed(monkeypatch, failure):
    clock = SimpleNamespace(now=1.)
    monkeypatch.setattr('eth_shadow.tracker.time', SimpleNamespace(monotonic=lambda:clock.now))
    node = MemoryOnly('2u.yaml', (0,0,0,0))
    node.feed(0, False, 0., 0., 0., 0., 0., 0.)
    clock.now += .05
    node.feed(1, True, 0., 0., 0., 0., 0., 0.)
    assert node.loop.active
    clock.now += .05
    if failure == 'duplicate':
        node.count_publishers.return_value = 2
    elif failure == 'stale':
        node.inputs.pop('sent')
    elif failure == 'nonfinite':
        node.model.infer = lambda raw: float('nan')
    elif failure == 'slow':
        def slow(raw):
            clock.now += .06
            return 1.
        node.model.infer = slow
    node.read_sample.return_value = (1100000000, 0., 0., 0., .15, 0., 0.,
                                     1. if failure == 'invalid_feedback' else 0.)
    node.tick()
    node.send.assert_called_with()
    assert node.fault and not node.loop.active and not node.loop.model.history
