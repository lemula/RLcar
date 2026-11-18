import json
from types import SimpleNamespace as NS

from std_msgs.msg import String

from tracking_experiment.recorder import ExperimentRecorder


def test_short_fault_and_recovery_both_reach_experiment_events():
    events = []
    node = NS(event=lambda kind, data: events.append((kind, data)))
    for valid in (False, True):
        ExperimentRecorder.pipeline_event(node, String(data=json.dumps({
            'component': 'mocap_pose_adapter', 'stage': 'validity_transition',
            'valid': valid, 'reason': 'warming up rear-axle velocity estimate'})))
    assert [event[1]['valid'] for event in events] == [False, True]
    assert all(event[0] == 'pipeline_event' for event in events)


def test_trace_paths_are_retained_per_process_and_duplicate_heartbeats_ignored():
    events = []
    node = NS(pipeline_paths={}, event=lambda kind, data: events.append((kind, data)))
    for pid in (1, 1, 2):
        ExperimentRecorder.pipeline_status(node, String(data=json.dumps({
            'component': 'controller', 'pid': pid, 'path': f'/results/{pid}/trace.jsonl'})))
    assert len(events) == 2
    assert set(node.pipeline_paths) == {('controller', 1), ('controller', 2)}
