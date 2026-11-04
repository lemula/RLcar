"""Recover plots from a closed CSV after an abrupt recorder/process exit."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from .core import atomic_json, render


def recover(directory):
    directory = Path(directory).expanduser()
    rows = []
    with (directory/'tracking.csv').open(newline='', encoding='utf-8') as fp:
        for raw in csv.DictReader(fp):
            row = dict(raw)
            try:
                for key in ['elapsed_s', 'x_m', 'y_m', 'cross_track_error_m',
                            'heading_error_rad', 'preview_error_m', 'speed_mps']:
                    row[key] = float(raw[key]) if raw.get(key) else None
                row['state_usable'] = raw.get('state_usable') == 'True'
                row['safety_enabled'] = raw.get('safety_enabled') == 'True'
                if row['elapsed_s'] is None or raw.get('frame_id') is None:
                    continue
            except (ValueError, TypeError):
                # A killed writer can leave a partial final line.
                continue
            rows.append(row)
    reference = directory/'reference_paths.json'
    document = json.loads(reference.read_text()) if reference.exists() else {}
    paths = {key: item['xy_m'] for key, item in document.items()}
    render(directory, rows, paths)
    summary_path = directory/'summary.json'
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    errors = [r['cross_track_error_m'] for r in rows if r['state_usable'] and
              r['safety_enabled'] and r['cross_track_error_m'] is not None]
    speeds = [r['speed_mps'] for r in rows if r['state_usable'] and
              r['safety_enabled'] and r['speed_mps'] is not None]
    summary.update(export_cause='offline_recovery', plots_exported=True,
                   updated_at=datetime.now(timezone.utc).isoformat(),
                   total_samples=len(rows), metric_samples=len(errors),
                   active_samples=sum(r['safety_enabled'] for r in rows),
                   plot_history_truncated=False,
                   max_active_valid_speed_mps=max(speeds) if speeds else None,
                   cross_track_rmse_m=math.sqrt(sum(e*e for e in errors)/len(errors)) if errors else None,
                   max_abs_cross_track_error_m=max(map(abs, errors)) if errors else None)
    atomic_json(summary_path, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    recover(args.directory)
    print('Recovered plots: '+str(args.directory))
