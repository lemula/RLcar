"""Fault injection at real receiver/SDK and subscriber validation boundaries."""
import json
import time
from types import MethodType, SimpleNamespace as NS

from nav_msgs.msg import Odometry
from rclpy.time import Time
import pytest
import zmq

from state_receive.pipeline_diagnostics import PipelineTrace, trace_publish
from state_receive.mocap_pose_adapter import MocapPoseAdapter
from state_receive.mocap_state import MocapConfig, MocapStateProcessor
from state_receive.sdk import LuMoSDKClient as sdk
from state_receive.sdk.LusterFrameStruct_pb2 import Frame


class Sink:
    def __init__(self):
        self.values = []

    def publish(self, message):
        self.values.append(message)


class Source:
    def __init__(self):
        self.messages = []

    def recv(self, *args):
        if not self.messages:
            raise zmq.Again()
        return self.messages.pop(0)


def frame(identifier, tracked=True):
    value = Frame(FrameId=identifier, TimeStamp=1,
                  uCameraSyncTime=1_000_000+identifier*10_000)
    body = value.rigidBodys.add()
    body.Id, body.Name, body.IsTrack = 1, 'truck', tracked
    body.qw = 1.
    return value.SerializeToString()


@pytest.fixture
def receiver(tmp_path, monkeypatch):
    source = Source()
    monkeypatch.setattr(sdk, 'subscriber', source, raising=False)
    trace = PipelineTrace('receiver_test', tmp_path)
    node = NS(pipeline_trace=trace, sdk=sdk, valid=False, reason='startup',
              diagnostic_outage=None, status={}, local_enabled=False,
              local_valid_pub=None, tf_broadcaster=None, world_frame='world',
              child_frame='rear_axle', last_sample_time=None, state_timeout=.2,
              get_clock=lambda: NS(now=lambda: Time(nanoseconds=time.time_ns())),
              processor=MocapStateProcessor(MocapConfig(
                  source_timestamp_field='uCameraSyncTime', source_timestamp_scale=1e-6)))
    for name in ('raw_pose_pub', 'odom_pub', 'speed_pub', 'valid_pub'):
        setattr(node, name, Sink())
    node.set_invalid = MethodType(MocapPoseAdapter.set_invalid, node)
    node.receive_callback = MethodType(MocapPoseAdapter.receive_callback, node)
    yield node, source, trace
    trace.close()


def feed(node, source, payload):
    source.messages.append(payload)
    node.receive_callback()


def test_empty_reads_are_not_decode_failures(receiver):
    node, source, trace = receiver
    node.receive_callback()
    assert trace.snapshot()['counts']['sdk_empty'] == 1
    assert 'sdk_recv' not in trace.snapshot()['counts']


def test_bytes_before_decode_error_and_original_rejection_survive(receiver):
    node, source, trace = receiver
    feed(node, source, b'\xff')
    counts = trace.snapshot()['counts']
    assert counts['sdk_recv'] == counts['sdk_decode_error'] == 1
    assert 'sdk_decoded' not in counts
    assert node.valid_pub.values[-1].data is False
    assert node.diagnostic_outage['reason'].startswith('receive/decode error:')
    node.last_sample_time = time.monotonic()-.3
    MocapPoseAdapter.watchdog(node)
    # Generic watchdog must not overwrite the initial cause of this episode.
    assert node.diagnostic_outage['reason'].startswith('receive/decode error:')


def test_tracked_pose_warmup_is_separate_from_odom_publication(receiver):
    node, source, trace = receiver
    feed(node, source, frame(1))
    assert len(node.raw_pose_pub.values) == 1
    assert not node.odom_pub.values
    assert trace.snapshot()['latest']['validation_accept']['velocity_ready'] is False
    for i in range(2, 10):
        feed(node, source, frame(i))
    assert node.valid and node.odom_pub.values
    counts = trace.snapshot()['counts']
    assert counts['world_odom_publish_enter'] == counts['world_odom_publish_return']
    assert node.diagnostic_outage is None


def test_duplicate_and_untracked_have_distinct_root_reasons(receiver):
    node, source, trace = receiver
    for i in range(1, 10):
        feed(node, source, frame(i))
    feed(node, source, frame(9))
    root = node.diagnostic_outage
    assert root['reason'] == 'duplicate or out-of-order frame ID'
    feed(node, source, frame(10, tracked=False))
    assert trace.snapshot()['latest']['validation_reject']['reason'] == 'selected rigid body is not tracked'
    assert node.diagnostic_outage == root
    assert not node.valid
    # Failure clears velocity history, so a tracked recovery pose still warms up.
    feed(node, source, frame(11))
    assert not node.valid and not trace.snapshot()['latest']['validation_accept']['velocity_ready']


def test_rotation_and_shutdown_preserve_valid_json_and_counters(tmp_path):
    trace = PipelineTrace('rotation', tmp_path, max_bytes=4096, backups=2)
    for i in range(150):
        trace.record('frame', index=i, padding='x'*100)
    trace.close()
    files = list(trace.directory.glob('trace.jsonl*'))
    assert 1 < len(files) <= 3
    records = [json.loads(line) for file in files for line in file.read_text().splitlines()]
    assert any(r['stage'] == 'trace_stopped' for r in records)
    summary = json.loads((trace.directory/'summary.json').read_text())
    assert summary['counts']['frame'] == 150
    assert summary['queue_dropped'] == summary['write_errors'] == 0
    assert not summary['writer_still_running']


def test_publish_return_is_not_emitted_when_publish_raises(tmp_path):
    trace = PipelineTrace('publish_error', tmp_path)
    try:
        def fail(message):
            raise RuntimeError('publisher failed')
        with pytest.raises(RuntimeError, match='publisher failed'):
            trace_publish(NS(pipeline_trace=trace), NS(publish=fail), Odometry(), 'odom_publish')
        counts = trace.snapshot()['counts']
        assert counts['odom_publish_enter'] == counts['odom_publish_error'] == 1
        assert 'odom_publish_return' not in counts
    finally:
        trace.close()
