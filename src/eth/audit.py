"""Replay recorded student-only decisions and check the causal control chain."""
import argparse
from contextlib import redirect_stdout
from functools import lru_cache
from io import StringIO
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .cli import csv_write, digest, load, write_json
from .drive import cases
from .plant.trajectory_generation import generate_trajectory
from .protocol import DT, PREVIEW_S, FORMAT, WINDOW, OBS, SCALE, STEER_LIMIT, DELTA_LIMIT, DelaySchedule


@lru_cache(maxsize=8)
def reference(scene):
    if not scene:
        return np.array([0.,400.]),np.zeros(2)
    with redirect_stdout(StringIO()):
        path = generate_trajectory(scene,x_res=.1)
    return path['s'],path['curvature']


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


@torch.inference_mode()
def replay(student, path, case, summary):
    rows = read(path)
    n = len(rows)
    require(n == int(summary['steps']) and n > 0,path)
    def col(name):
        x = np.asarray([float(r[name]) for r in rows])
        require(np.isfinite(x).all(), name)
        return x
    current = np.stack([col(f'input_{i}') for i in range(OBS)],axis=1).astype(np.float32)
    history = np.concatenate([np.repeat(current[:1],WINDOW-1,axis=0), current],axis=0)
    windows = torch.from_numpy(history).unfold(0,WINDOW,1).transpose(1,2)
    predicted = torch.cat([student(x.contiguous())[0].tanh() for x in windows.split(512)]).numpy()*DELTA_LIMIT
    request, sent, applied = map(col,('requested_delta_deg','sent_deg','applied_deg'))
    discrepancy = float(np.max(np.abs(predicted-request)))
    require(discrepancy < 1e-4, f'{path}: replay discrepancy {discrepancy}')
    schedule = DelaySchedule(case)
    ages = np.array([schedule.current]+[schedule.advance(i) for i in range(1,n)])
    np.testing.assert_array_equal(ages[:,0],col('sensor_delay'))
    np.testing.assert_array_equal(ages[:,1],col('actuator_delay'))
    np.testing.assert_allclose(col('time_s'), (1+np.arange(n))*DT,atol=1e-8)
    previous = np.r_[0., sent[:-1]]
    np.testing.assert_allclose(current[:,8]*SCALE[8],previous,atol=1e-5)
    require(max(abs(request)) <= DELTA_LIMIT+1e-6, 'Delta out of range')
    np.testing.assert_allclose(np.clip(previous+request,-STEER_LIMIT,STEER_LIMIT),sent,atol=1e-6)
    np.testing.assert_allclose(sent-previous,col('sent_delta_deg'),atol=1e-6)
    index = np.arange(n)-ages[:,1]
    np.testing.assert_allclose(np.where(index>=0,sent[index.clip(0)],0.),applied,atol=1e-6)
    # Before tick t only the state after t-1-delay is available; negative indices are reset padding.
    sample = np.arange(n)-1-ages[:,0]
    valid = sample>=0
    fields = [(0,'ey_m'),(1,'ey_rate_mps'),(2,'heading_rad'),(3,'heading_rate_radps'),
              (6,'speed_kmh'),(7,'wheel_feedback_deg')]
    has_dynamics = 'beta_rad' in rows[0] and 'yaw_rate_radps' in rows[0]
    if has_dynamics:
        fields.extend([(4,'beta_rad'),(5,'yaw_rate_radps')])
    for j,field in fields:
        actual = col(field)/(3.6 if j==6 else 1.)
        np.testing.assert_allclose(current[valid,j]*SCALE[j],actual[sample[valid]],atol=2e-5)
    # Curvatures must come from the aged station and aged speed, not the
    # latest plant state. At reset the queue is filled with the initial frame.
    t = np.where(valid,sample+1,0)
    stations = np.r_[0.,col('station_m')][t]
    speeds = np.r_[case.speed_kmh,col('speed_kmh')][t]/3.6
    s,curvature = reference(case.scene)
    if case.start_fraction:
        # Only for explicit development-window stress tests. Mirror reset's
        # quantization to the preceding route sample and local station origin.
        start = case.start_fraction*(s[-1]-case.segment_m)
        j = max(0,int(np.searchsorted(s,start,side='right'))-1)
        s,curvature = s[j:]-s[j],curvature[j:]
    expected = np.interp(stations[:,None]+np.maximum(0.,speeds[:,None])*PREVIEW_S,s,curvature)
    error = float(np.max(abs(current[:,9:]*SCALE[9:]-expected)))
    require(error<1.e-6,f'{path}: incorrect curvature preview {error}')
    reset = np.flatnonzero(~valid)
    measured = np.r_[0:8,9:OBS]
    np.testing.assert_allclose(current[reset][:,measured],
                               np.repeat(current[:1,measured],len(reset),axis=0),atol=1e-7)
    ey = col('ey_m')
    heading = col('heading_rad')
    station = col('station_m')
    route = float(summary['route'])
    finished = bool(station[-1]>=route-.15 and max(abs(ey))<=6. and max(abs(heading))<=np.pi/3)
    require(finished == (rows[-1]['reason']=='finish') == bool(int(summary['finished'])),path)
    require(rows[-1]['reason']==summary['reason'] and not any(r['reason'] for r in rows[:-1]),path)
    rmse = float(np.sqrt(np.mean(ey**2)))
    require(abs(rmse-float(summary['rmse'])) < 1e-6,path)
    return dict(case=case.key, finished=int(finished), steps=n, max_replay_error_deg=discrepancy,
                checked_state_columns=len(fields)+6,max_preview_error_inv_m=error,
                rmse_m=rmse, peak_m=float(max(abs(ey))), route_m=route, distance_m=station[-1],
                rms_increment_deg=float(np.sqrt(np.mean((sent-previous)**2))),
                sensor_min=int(ages[:,0].min()), sensor_max=int(ages[:,0].max()),
                actuator_min=int(ages[:,1].min()), actuator_max=int(ages[:,1].max()))

def audit(folder):
    cfg = json.loads((folder/'manifest.json').read_text())
    args = argparse.Namespace(**cfg['args'])
    require(cfg['format']==FORMAT and args.rollin=='student' and args.audit_inputs and not args.collect
            and not args.noise and not args.blend and not args.teacher and not args.segments,
            'Requires independent full-route student evaluation')
    sha = digest(Path(args.student))
    require(cfg['checkpoints']=={'student':sha},'Model archive mismatch')
    torch.set_num_threads(2)
    student = load(Path(args.student),'student')
    scores = read(folder/'summary.csv')
    planned = list(cases(args))
    require(len(scores)==len(planned)==len(set(c.key for c in planned)),'Case coverage mismatch')
    results = []
    for i,(case,summary) in enumerate(zip(planned,scores)):
        require(case.key==summary['case'],case.key)
        results.append(replay(student,folder/f'{i:04d}_{case.key}.csv',case,summary))
    csv_write(folder/'verified.csv',results)
    report = dict(checkpoint_sha256=sha, summary_sha256=digest(folder/'summary.csv'),
                  manifest_sha256=digest(folder/'manifest.json'),completed=len(results),
                  finished=sum(x['finished'] for x in results), steps=sum(x['steps'] for x in results),
                  min_checked_state_columns=min(x['checked_state_columns'] for x in results),
                  max_preview_error_inv_m=max(x['max_preview_error_inv_m'] for x in results),
                  max_replay_error_deg=max(x['max_replay_error_deg'] for x in results),
                  mean_case_rmse_m=float(np.mean([x['rmse_m'] for x in results])),
                  worst_case_rmse_m=max(x['rmse_m'] for x in results),
                  peak_m=max(x['peak_m'] for x in results))
    write_json(folder/'audit.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',nargs='+',type=Path)
    for directory in parser.parse_args().folders:
        audit(directory)
