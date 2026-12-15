"""Aggregate audited, unassisted student laps; every trial has equal weight."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import json

import numpy as np

from .audit import read, require
from .cli import csv_write, digest, write_json
from .protocol import DELAYS

DELAY_NAMES = ['0000','2727','4848','6868','8989','10-15/10-15']


def metrics(rows):
    finished = [x for x in rows if int(x['finished'])]
    worst = max(rows,key=lambda x:float(x['peak']))
    def mean(key):
        return float(np.mean([float(x[key]) for x in finished])) if finished else None
    return dict(count=len(rows),finished=len(finished),mean_lap_rmse_m=mean('rmse'),
                mean_p95_m=mean('p95'),worst_lap_rmse_m=max(float(x['rmse']) for x in rows),
                peak_m=float(worst['peak']),worst_peak_case=worst['case'],
                mean_rms_increment_deg=mean('rms_increment'),
                distance_km=sum(float(x['distance']) for x in rows)/1000.,
                steps=sum(int(x['steps']) for x in rows))


def report(folders,output,full):
    data, hashes, seen = [],set(),set()
    for folder in folders:
        audit = json.loads((folder/'audit.json').read_text())
        cfg = json.loads((folder/'manifest.json').read_text())
        for filename in ('summary','manifest'):
            target = folder/(filename+('.json' if filename=='manifest' else '.csv'))
            require(audit.get(filename+'_sha256')==digest(target),'Re-audit after changing '+filename)
        sha = digest(Path(cfg['args']['student']))
        require(sha==audit['checkpoint_sha256']==cfg['checkpoints']['student'],'Wrong student checkpoint')
        hashes.add(sha)
        scores, verified = read(folder/'summary.csv'),read(folder/'verified.csv')
        require(audit['completed']==len(scores)==len(verified),'Mismatched audit rows')
        for row,check in zip(scores,verified):
            require(row['case']==check['case'] and row['finished']==check['finished'],'Wrong case')
            require(abs(float(row['rmse'])-float(check['rmse_m']))<1e-6,'Wrong RMSE')
            require(abs(float(row['peak'])-float(check['peak_m']))<1e-6,'Wrong peak')
            s,v,d = int(row['scene']),int(row['speed']),int(row['delay'])
            key = (s,v,d,row['seed'] if d else None)
            require(key not in seen,'Duplicate case '+str(key))
            seen.add(key)
            data.append(dict(**row,delay_name=DELAY_NAMES[d],source=str(folder)))
    require(len(hashes)==1,'Cannot pool scores for different policies')
    if full:
        expected = set(product(range(1,8),(25,36),range(len(DELAYS))))
        require({k[:3] for k in seen}==expected,'Missing full-route combinations')
    output.mkdir(parents=True,exist_ok=False)
    csv_write(output/'trials.csv',data)
    groups = []
    for keys in [('scene',),('speed',),('delay',),('speed','delay')]:
        group = defaultdict(list)
        for row in data:
            group[tuple(row[k] for k in keys)].append(row)
        for values,rows in sorted(group.items()):
            g = dict(scene='all',speed='all',delay='all')
            g.update(dict(zip(keys,values)))
            if g['delay']!='all':
                g['delay']=DELAY_NAMES[int(g['delay'])]
            groups.append(dict(**g,**metrics(rows)))
    csv_write(output/'groups.csv',groups)
    result = dict(checkpoint_sha256=hashes.pop(),all=metrics(data))
    for name,filter_ in [('delayed',lambda r:r['delay']!='0'),('holdout',lambda r:r['scene']=='7'),
                         ('largest_delay',lambda r:r['delay']=='5')]:
        subset = list(filter(filter_,data))
        if subset:
            result[name]=metrics(subset)
    write_json(output/'report.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folders',nargs='+',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--full',action='store_true')
    args=p.parse_args()
    report(args.folders,args.output,args.full)
