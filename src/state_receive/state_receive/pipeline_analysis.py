"""Analyze local stage evidence without attributing unobserved network loss."""
from collections import Counter
import json
from pathlib import Path


def analyze(root):
    root = Path(root)
    components, publications, deliveries = [], {}, []
    for directory in sorted(root.glob('*')):
        if not directory.is_dir():
            continue
        records = []
        for file in directory.glob('trace.jsonl*'):
            for line in file.read_text(encoding='utf-8').splitlines():
                try:
                    records.append(json.loads(line))
                except ValueError:
                    continue
        if not records:
            continue
        records.sort(key=lambda value: value['monotonic_ns'])
        gaps, previous = {}, {}
        reasons = Counter()
        counts = Counter()
        episodes, rejected, decode_errors = [], [], []
        for record in records:
            stage, stamp = record['stage'], record['monotonic_ns']
            counts[stage] += 1
            if stage in previous:
                gap = (stamp-previous[stage])/1e6
                if stage not in gaps or gap > gaps[stage]['gap_ms']:
                    gaps[stage] = dict(gap_ms=gap, end_wall_time_ns=record['wall_time_ns'],
                                       end_monotonic_ns=stamp)
            previous[stage] = stamp
            if stage in ('validation_reject', 'odom_reject'):
                reason = record.get('reason') or '; '.join(record.get('reasons', []))
                reasons[reason or 'unspecified rejection'] += 1
                rejected.append(record)
            if stage in ('receive_error', 'sdk_decode_error'):
                decode_errors.append(record)
            if stage == 'validity_transition':
                episodes.append(record)
            if stage in ('world_odom_publish_return', 'local_odom_publish_return'):
                publications[(record['frame'], record['stamp_ns'])] = stamp
            if stage == 'odom_callback':
                deliveries.append(record)
        summary_file = directory/'summary.json'
        cumulative = json.loads(summary_file.read_text()) if summary_file.exists() else None
        components.append(dict(component=records[0]['component'], directory=str(directory),
                               observed_counts=dict(counts), cumulative=cumulative,
                               max_gap=gaps, rejection_reasons=dict(reasons),
                               validity_transitions=episodes,
                               decode_errors=decode_errors[:30], rejections=rejected[:100]))
    # Match exact frame+ROS stamp; source FrameId is mapped at publisher events.
    for component in components:
        samples = []
        unmatched = negative = 0
        for delivery in deliveries:
            if delivery['component'] != component['component']:
                continue
            pub = publications.get((delivery['frame'], delivery['stamp_ns']))
            if pub is None:
                unmatched += 1
                continue
            delay = (delivery['monotonic_ns']-pub)/1e6
            # Subscriber may execute before publisher's return; preserve that fact.
            negative += delay < 0
            samples.append(delay)
        if samples:
            samples.sort()
            component['publish_return_to_callback_ms'] = dict(
                matched=len(samples), unmatched=unmatched, negative_count=negative,
                minimum=samples[0], maximum=samples[-1],
                median=samples[len(samples)//2], p99=samples[min(len(samples)-1, int(len(samples)*.99))])
    result = dict(components=components,
                  limitation='No source-side capture. TCP counters/packets do not prove complete ZMTP message delivery. '
                             'Negative publish-return to callback differences can occur with concurrent processes. '
                             'Rotated traces cover recent history; cumulative counters cover the entire run.')
    return result
