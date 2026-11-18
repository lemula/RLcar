import json
from pathlib import Path

from state_receive.pipeline_analysis import analyze


def test_analysis_matches_exact_stamp_and_frame_and_keeps_reject_reason(tmp_path):
    rows = {
        'receiver': [
            dict(stage='world_odom_publish_return', monotonic_ns=100, frame='world', stamp_ns=50),
            dict(stage='validation_reject', monotonic_ns=200, reason='position jump exceeds limit'),
        ],
        'controller': [
            dict(stage='odom_callback', monotonic_ns=150, frame='world', stamp_ns=50),
            dict(stage='odom_callback', monotonic_ns=250, frame='different', stamp_ns=50),
        ],
    }
    for name, values in rows.items():
        directory = tmp_path/name
        directory.mkdir()
        (directory/'trace.jsonl').write_text('\n'.join(
            json.dumps(dict(component=name, wall_time_ns=1000, **value)) for value in values))
    result = {row['component']: row for row in analyze(tmp_path)['components']}
    delay = result['controller']['publish_return_to_callback_ms']
    assert delay['matched'] == delay['unmatched'] == 1
    assert result['receiver']['rejection_reasons'] == {'position jump exceeds limit': 1}
