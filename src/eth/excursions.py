"""Independent geometry and excursion diagnostics for audited full routes."""
import argparse
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path

import numpy as np

from .audit import read, require
from .cli import csv_write, digest, write_json
from .plant.trajectory_generation import generate_trajectory
from .protocol import DT
from .report import DELAY_NAMES


def blocks(mask):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    return edges.reshape((-1,2))


def geometry(scene):
    with redirect_stdout(StringIO()):
        route = generate_trajectory(scene,x_res=.1)
    # The zero-offset C-Class run starts at the origin with zero yaw.
    a = route['yaw'][0]
    c,s = np.cos(a),np.sin(a)
    xy = np.column_stack((route['x'],route['y']))
    return route['s'], (xy-xy[0])@np.array([[c,-s],[s,c]])


def inputs(path):
    names = ('time_s','station_m','ey_m','x_m','y_m','heading_rad','sent_deg','sent_delta_deg',
             'sensor_delay','actuator_delay','applied_deg','speed_kmh')
    with path.open(encoding='utf-8-sig') as f:
        header = next(csv.reader(f))
        values = np.loadtxt(f,delimiter=',',usecols=[header.index(k) for k in names],ndmin=2)
    require(np.isfinite(values).all(),path)
    return dict(zip(names,values.T))


def project(path,trace):
    # Reconstruct ey from X/Y and recorded station. Either adjacent tangent
    # may have been selected at an exact polyline vertex.
    s,xy = path
    pos = np.column_stack((trace['x_m'],trace['y_m']))
    at = trace['station_m']
    ey = trace['ey_m']
    j0 = np.searchsorted(s, at-1e-7, side='left')-1
    j1 = np.searchsorted(s, at+1e-7, side='right')-1
    def offset(j):
        j = np.clip(j,0,len(s)-2)
        delta = pos-xy[j]
        vector = xy[j+1]-xy[j]
        return (delta[:,1]*vector[:,0]-delta[:,0]*vector[:,1])/np.linalg.norm(vector,axis=1)
    err = float(np.max(np.minimum(abs(offset(j0)-ey),abs(offset(j1)-ey))))
    require(err<1e-4,f'Coordinate frame discrepancy: {err}')
    return err


def intervals(trace):
    e = abs(trace['ey_m'])
    t,s = trace['time_s'],trace['station_m']
    recovery = blocks(e<=.5)
    recovery = recovery[(recovery[:,1]-recovery[:,0])>=round(1./DT),0]
    events = []
    for start,end in blocks(e>1.):
        peak = int(start+np.argmax(e[start:end]))
        j = np.searchsorted(recovery,end)
        k = int(recovery[j]) if j<len(recovery) else None
        events.append(dict(start_s=float(t[start]),end_s=float(t[end-1]),duration_s=float((end-start)*DT),
                           start_m=float(s[start]),end_m=float(s[end-1]),peak_m=float(e[peak]),
                           peak_at_m=float(s[peak]),peak_at_s=float(t[peak]),
                           recovery_s=float(t[k]-t[peak]) if k is not None else '',
                           recovery_m=float(s[k]-s[peak]) if k is not None else ''))
    return events


def diagnose(folder,out):
    scores = read(folder/'summary.csv')
    audit = json.loads((folder/'audit.json').read_text())
    cfg = json.loads((folder/'manifest.json').read_text())
    require(digest(Path(cfg['args']['student']))==audit['checkpoint_sha256'],'Wrong student')
    require(audit['completed']==len(scores) and len(scores)>0,'Missing audit')
    out.mkdir(exist_ok=False,parents=True)
    results,events,paths = [],[],{}
    counts = np.zeros(3,dtype=np.int64)
    total = 0
    for i,row in enumerate(scores):
        scene,speed,d = [int(row[key]) for key in ['scene','speed','delay']]
        if scene not in paths:
            paths[scene]=geometry(scene)
        identity = dict(case=row['case'],scene=scene,speed=speed,delay=DELAY_NAMES[d],seed=row['seed'])
        trace = inputs(folder/f"{i:04d}_{row['case']}.csv")
        discrepancy = project(paths[scene],trace)
        e = np.abs(trace['ey_m'])
        require(len(e)==int(row['steps']) and abs(e.max()-float(row['peak']))<1e-6,'Trace mismatch')
        require(abs(float(np.sqrt(np.mean(e**2)))-float(row['rmse']))<1e-6,'RMSE mismatch')
        spans = intervals(trace)
        events.extend([{**identity,**span} for span in spans])
        exceeded = (e[:,None]>[.5,1.,2.]).sum(0)
        counts+=exceeded
        total+=len(e)
        peak = int(e.argmax())
        results.append(dict(**identity,steps=len(e),rmse_m=float(row['rmse']),peak_m=float(e[peak]),
                            peak_station_m=float(trace['station_m'][peak]),peak_time_s=float(trace['time_s'][peak]),
                            max_heading_deg=float(np.rad2deg(abs(trace['heading_rad']).max())),
                            max_command_deg=float(abs(trace['sent_deg']).max()),
                            max_increment_deg=float(abs(trace['sent_delta_deg']).max()),
                            max_arrival_change_deg=float(abs(np.diff(trace['applied_deg'],prepend=0.)).max()),
                            above_05_s=float(exceeded[0]*DT),above_1_s=float(exceeded[1]*DT),
                            above_2_s=float(exceeded[2]*DT),excursions=len(spans),
                            longest_above_1_s=max([0.]+[a['duration_s'] for a in spans]),
                            max_coordinate_discrepancy_m=discrepancy))
    csv_write(out/'diagnostics.csv',results)
    if events:
        csv_write(out/'excursions.csv',events)
    metrics = dict(checkpoint_sha256=audit['checkpoint_sha256'],trials=len(results),steps=total,
                   fraction_above_05_1_2_m=(counts/total).tolist(),
                   laps_above_05_1_2_m=[sum(x['peak_m']>n for x in results) for n in (.5,1.,2.)],
                   peak=max(results,key=lambda x:x['peak_m']),
                   max_coordinate_discrepancy_m=max(x['max_coordinate_discrepancy_m'] for x in results),
                   max_command_deg=max(x['max_command_deg'] for x in results),
                   max_increment_deg=max(x['max_increment_deg'] for x in results),
                   max_arrival_change_deg=max(x['max_arrival_change_deg'] for x in results),
                   count_above_1_m=len(events),unrecovered_by_end=sum(x['recovery_s']=='' for x in events),
                   longest=max(events,key=lambda x:x['duration_s']) if events else None,
                   worst=max(events,key=lambda x:x['peak_m']) if events else None)
    write_json(out/'metrics.json',metrics)
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    diagnose(a.folder,a.output)
