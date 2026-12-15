"""Offline PP4 path replay and idealized bicycle screening. No ROS I/O."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from .adapter import ROUTES, TEST_PATHS, Shadow, Template
from .policy import Student, STUDENT_SHA, model_dir
from .protocol import DT

WB = .51
LIMIT = 20.
END = .10
LOSS = .50


def sample(route, s):
    return tuple(float(np.interp(s, route.s, a)) for a in
                 (route.xy[:, 0], route.xy[:, 1], route.yaw, route.curvature))


def run(route, student, mode):
    route.station = 0.
    model = Shadow(route, student)
    speed, length = route.speed, float(route.s[-1])
    ds = speed * DT
    x, y, yaw, _ = sample(route, 0.)
    wheel = 0.
    rows = []
    reason = 'timeout'
    for k in range(math.ceil(1.5 * length / ds) + 1):
        if mode == 'replay':
            target = min(k * ds, length)
            x, y, yaw, curvature = sample(route, target)
            wheel = math.atan(WB * curvature)
        rate = speed * math.tan(wheel) / WB
        result = model.step(10**9 + k * round(DT*1e9), x, y, yaw, speed, 0., rate, wheel)
        station = result['station_m']
        rx, ry, _, _ = sample(route, station)
        distance = math.hypot(x-rx, y-ry)
        angle = result['virtual_steering_deg']
        if not all(map(math.isfinite, [*result['raw'], station, distance, angle])):
            raise ValueError('Invalid model output')
        rows.append(dict(t_s=k*DT, station_m=station, x_m=x, y_m=y, yaw_rad=yaw,
                         x_ref_m=rx, y_ref_m=ry, ey_m=result['raw'][0], distance_m=distance,
                         wheel_deg=math.degrees(wheel), virtual_deg=angle,
                         delta_deg=result['requested_delta_deg']))
        if mode == 'replay':
            if abs(station-target) > .001:
                raise ValueError(f'Branch mismatch at {target} m: {station}')
            if target >= length:
                reason = 'replay_complete'
                break
            continue
        if distance > LOSS:
            reason = 'distance_limit'
            break
        if length - station <= END and math.hypot(x-route.xy[-1,0], y-route.xy[-1,1]) <= END:
            reason = 'goal'
            break
        # Downstream wheel limit only. Preserve the original ETH virtual accumulator.
        wheel = math.radians(min(LIMIT, max(-LIMIT, angle)))
        turn = ds * math.tan(wheel) / WB
        x += ds * math.cos(yaw + turn/2)
        y += ds * math.sin(yaw + turn/2)
        yaw += turn
    errors = np.array([r['ey_m'] for r in rows])
    summary = dict(path=route.file.name, mode=mode, points=len(route.s), speed_mps=speed,
                   length_m=length, samples=len(rows), reason=reason,
                   final_station_m=station, peak_virtual_deg=max(abs(r['virtual_deg']) for r in rows))
    if mode == 'bicycle':
        near_end = [math.hypot(r['x_m']-route.xy[-1, 0], r['y_m']-route.xy[-1, 1])
                    for r in rows if length-r['station_m'] <= .5]
        summary['closest_goal_last_0p5_m'] = min(near_end, default=None)
        summary.update(rmse_m=float(np.sqrt(np.mean(errors**2))),
                       peak_abs_ey_m=float(np.max(np.abs(errors))),
                       peak_distance_m=max(r['distance_m'] for r in rows))
    return summary, rows


def check(folder, model, out=None):
    results = []
    if out is not None:
        out.mkdir(parents=True, exist_ok=False)
    for filename in ROUTES:
        route = Template(folder / filename)
        for mode in ('replay', 'bicycle'):
            summary, rows = run(route, model, mode)
            print(json.dumps(summary, allow_nan=False), flush=True)
            results.append(summary)
            if out is not None:
                with (out / f'{route.file.stem}_{mode}.csv').open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
    if out is not None:
        report = dict(student_sha256=STUDENT_SHA, wheelbase_m=WB, wheel_limit_deg=LIMIT,
                      step_s=DT, goal_m=END, distance_limit_m=LOSS, results=results)
        (out / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='New directory for traces and summary')
    args = parser.parse_args()
    check(TEST_PATHS, Student(model_dir()), args.output)
