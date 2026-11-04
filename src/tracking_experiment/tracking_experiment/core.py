"""Geometry and artifact writers independent of ROS."""

import json
import math
import os
from pathlib import Path


def project(x, y, yaw, points):
    """Signed distance to the nearest nonzero segment, heading and reference pose."""
    best = None
    for first, second in zip(points, points[1:]):
        dx, dy = second[0] - first[0], second[1] - first[1]
        length2 = dx * dx + dy * dy
        if length2 < 1e-12:
            continue
        t = min(1., max(0., ((x-first[0])*dx+(y-first[1])*dy)/length2))
        rx, ry = first[0]+t*dx, first[1]+t*dy
        d2 = (x-rx)**2+(y-ry)**2
        if best is None or d2 < best[0]:
            heading = math.atan2(dy, dx)
            error = math.atan2(math.sin(yaw-heading), math.cos(yaw-heading))
            # At endpoints signed perpendicular error alone understates distance.
            sign = 1. if dx*(y-ry)-dy*(x-rx) >= 0 else -1.
            best = (d2, sign*math.sqrt(d2), error, rx, ry, heading)
    return None if best is None else best[1:]


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                         encoding='utf-8')
    os.replace(temporary, path)


def render(directory, rows, paths):
    """Plot each coordinate session separately; never join different frames."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    directory = Path(directory)
    fig, ax = plt.subplots(figsize=(10, 5))
    plotted = False
    for frame, points in paths.items():
        if points:
            ax.plot([p[0] for p in points], [p[1] for p in points], '--',
                    label='reference '+frame[-8:])
            plotted = True
    # Break the trace whenever samples are invalid, frame changes or gap > 0.5 s.
    segments, segment, previous = [], [], None
    for row in rows:
        valid = row['state_usable'] and row['x_m'] is not None
        if (not valid or (previous is not None and
                (row['frame_id'] != previous['frame_id'] or
                 row['elapsed_s']-previous['elapsed_s'] > .5))):
            if segment:
                segments.append(segment)
            segment = []
        if valid:
            segment.append(row)
        previous = row
    if segment:
        segments.append(segment)
    for index, part in enumerate(segments):
        ax.plot([r['x_m'] for r in part], [r['y_m'] for r in part],
                label='actual '+part[0]['frame_id'][-8:] if index < 8 else None)
        plotted = True
    if not plotted:
        ax.text(.5, .5, 'No valid trajectory samples', ha='center', transform=ax.transAxes)
    if plotted:
        ax.legend(fontsize=8)
    ax.set(xlabel='X (m)', ylabel='Y (m)', title='Reference and measured rear-axle path')
    ax.axis('equal')
    ax.grid(True)
    fig.tight_layout()
    temporary = directory/'trajectory.tmp.png'
    fig.savefig(temporary, dpi=150)
    plt.close(fig)
    os.replace(temporary, directory/'trajectory.png')

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for key, label, axis in [('cross_track_error_m', 'Cross-track error (m)', axes[0]),
                             ('heading_error_rad', 'Heading error (rad)', axes[1]),
                             ('preview_error_m', 'PID preview error (m)', axes[2])]:
        values = [(r['elapsed_s'], r[key] if r[key] is not None else math.nan) for r in rows]
        if any(math.isfinite(v[1]) for v in values):
            axis.plot([v[0] for v in values], [v[1] for v in values])
        else:
            axis.text(.5, .5, 'No valid samples', ha='center', transform=axis.transAxes)
        axis.set_ylabel(label)
        axis.grid(True)
    axes[-1].set_xlabel('Time since recorder start (s)')
    fig.tight_layout()
    temporary = directory/'errors.tmp.png'
    fig.savefig(temporary, dpi=150)
    plt.close(fig)
    os.replace(temporary, directory/'errors.png')
