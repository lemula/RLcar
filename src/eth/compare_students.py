"""Paired unassisted CarSim student trials with a common-distance comparison."""
import argparse
import json
from pathlib import Path

import numpy as np

from .audit import read,require
from .cli import csv_write,digest,write_json
from .excursions import inputs
from .report import DELAY_NAMES


def prepare(folder):
    cfg = json.loads((folder/'manifest.json').read_text())
    audit = json.loads((folder/'audit.json').read_text())
    require(digest(folder/'manifest.json')==audit['manifest_sha256'],'Stale manifest')
    require(digest(folder/'summary.csv')==audit['summary_sha256'],'Stale summary')
    require(digest(Path(cfg['args']['student']))==audit['checkpoint_sha256'],'Wrong student')
    require(not cfg['args']['teacher'] and not cfg['args']['collect'],'Assisted run')
    rows = read(folder/'summary.csv')
    items = {r['case']:(r,folder/f"{i:04d}_{r['case']}.csv") for i,r in enumerate(rows)}
    require(len(items)==len(rows)==audit['completed'],'Incomplete trials')
    return cfg,items


def shared(first,second):
    size = min(len(r['station_m']) for r in (first,second))
    for col in ('sensor_delay','actuator_delay'):
        np.testing.assert_array_equal(first[col][:size],second[col][:size])
    end = float(min(np.max(x['station_m']) for x in (first,second)))
    require(end>0.,'Zero shared distance')
    grid = np.linspace(0.,end,max(2,int(end*4)+1))
    out = []
    for trace in (first,second):
        s,idx = np.unique(np.maximum.accumulate(trace['station_m']),return_index=True)
        values = np.interp(grid,s,trace['ey_m'][idx])
        out.append(float(np.sqrt(np.mean(values**2))))
    return end,out


def compare(a,b,output):
    cfg,left = prepare(a)
    other,right = prepare(b)
    for key in ['dt','format','tracks','car','sim','weights']:
        require(cfg[key]==other[key], 'Incompatible experiment: '+key)
    for src in ['protocol.py','carsim.py','learning.py',str(Path('plant')/'trajectory_generation.py'),str(Path('plant')/'carsim_backend.py')]:
        require(cfg['sources'][src]==other['sources'][src], 'Different source '+src)
    require(set(left)==set(right),'Conditions do not match')
    rows = []
    for k,(old,first) in left.items():
        new,second = right[k]
        require(abs(float(old['route'])-float(new['route']))<1.e-6,'Different path')
        end,(old_shared,new_shared) = shared(inputs(first),inputs(second))
        r=dict(case=k,scene=old['scene'],speed=old['speed'],delay=DELAY_NAMES[int(old['delay'])],
               route_m=old['route'],shared_m=end,prior_shared_rmse_m=old_shared,
               new_shared_rmse_m=new_shared,change_m=new_shared-old_shared)
        for name,source in (('prior',old),('new',new)):
            for metric in ('finished','reason','distance','peak','rms_increment'):
                r[f'{name}_{metric}']=source[metric]
            r[f'{name}_lap_rmse_m']=float(source['rmse']) if int(source['finished']) else ''
        rows.append(r)
    summary = dict(prior=cfg['checkpoints']['student'],new=other['checkpoints']['student'],
                   prior_source=str(a),new_source=str(b),count=len(rows),
                   shared_rmse_lower=sum(x['change_m']<0. for x in rows))
    paired = [r for r in rows if int(r['prior_finished']) and int(r['new_finished'])]
    summary['both_finished']=len(paired)
    for name in ('prior','new'):
        summary[name+'_finished']=sum(int(x[name+'_finished']) for x in rows)
        summary[name+'_mean_shared_rmse_m']=float(np.mean([x[name+'_shared_rmse_m'] for x in rows]))
        if paired:
            summary[name+'_mean_lap_rmse_when_both_finished_m']=float(np.mean(
                [x[name+'_lap_rmse_m'] for x in paired]))
    output.mkdir(exist_ok=False,parents=True)
    csv_write(output/'pairs.csv',rows)
    write_json(output/'comparison.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prior',type=Path)
    parser.add_argument('student',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    compare(args.prior,args.student,args.output)
