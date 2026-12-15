"""Run fixed development stress windows in CarSim, never as full-lap results."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import torch

from .audit import read, require, replay
from .carsim import CarSim
from .cli import LOCAL_SIMFILE, csv_write, load, status, write_json
from .drive import episode, manifest, summary
from .plant import carsim_backend, trajectory_generation
from .protocol import Case, DELAYS, RewardWeights


def select(ranking, count):
    base = min(int(x['seed']) for x in ranking)
    require(0<count<=len(ranking) and len({x['model'] for x in ranking})==1,
            'Use a single, fixed screening reference')
    require(all(int(x['scene'])==6 and float(x['start']) in (1000.,1780.,1840.) for x in ranking),
            'Expected the acute screening table, training route 6 only')
    with redirect_stdout(StringIO()):
        s = trajectory_generation.generate_trajectory(6,x_res=.1)['s']
    length = 195.
    cases = []
    for row in sorted(ranking,key=lambda x: -float(x['peak']))[:count]:
        sensor = int(row['seed'])
        rep, remainder = divmod(sensor-base,13)
        require(not remainder,'Bad screen seed')
        initial = float(row['start'])
        case = Case(6,int(row['speed']),DELAYS[int(row['delay'])],
                    (sensor,base+994+19*rep),start_fraction=initial/(s[-1]-length),segment_m=length)
        j = np.searchsorted(s,case.start_fraction*(s[-1]-length),side='right')-1
        cases.append((case,float(s[j]),float(row['peak'])))
    return cases


def run(args):
    torch.set_num_threads(1)
    out = args.output
    chosen = select(read(args.ranking),args.count)
    policy = load(args.student,'student')
    out.mkdir(parents=True,exist_ok=False)
    cfg=manifest(args)
    cfg.update(test='selected turn segments only, not full laps',selection_count=len(chosen))
    write_json(out/'manifest.json',cfg)
    options=argparse.Namespace(collect=False,audit_inputs=True,rollin='student')
    results=[]
    with CarSim(carsim_backend,trajectory_generation,LOCAL_SIMFILE,out/'plant',RewardWeights()) as env:
        for i,(case,origin,screen_peak) in enumerate(chosen):
            rows,_=episode(env,case,None,policy,options,None)
            row=summary(case,env,rows)
            path=out/f'{i:04d}_{case.key}.csv'
            csv_write(path,rows)
            check=replay(policy,path,case,row)
            row.update(start_m=origin,reference_screen_peak=screen_peak,
                       actuator_seed=case.seeds[1],max_replay_error_deg=check['max_replay_error_deg'])
            results.append(row)
            csv_write(out/'segments.csv',results)
            status(out,'segment',number=i+1,peak=row['peak'],finished=row['finished'])
    status(out,'complete',completed=len(results),finished=sum(x['finished'] for x in results),
           worst_peak_m=max(x['peak'] for x in results),mean_segment_rmse_m=np.mean([x['rmse'] for x in results]),
           max_replay_error_deg=max(x['max_replay_error_deg'] for x in results))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--student',required=True,type=Path)
    p.add_argument('--ranking',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--count',type=int,default=12)
    run(p.parse_args())
