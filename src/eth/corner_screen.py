"""Rank candidate students on development curves only. This is NOT a CarSim test."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from .cli import csv_write, digest, load
from .identify import response, response_parameters
from .protocol import Case, DelaySchedule, DELAYS, DT, SCALE, PREVIEW_S, WINDOW, MAX_DELAY, STEER_LIMIT, DELTA_LIMIT
from .refine import paths
from .stress import F25

# Begin far enough before the turn for the command queue to fill.
SEGMENTS = [(2,0.),(4,70.),(5,520.),(5,1480.),(5,3010.),(6,880.),(6,1740.),(6,3305.),(6,3550.)]


def setup(seed, repeats, duration, acute=False, extreme_only=False):
    segments = [(6,1000.),(6,1780.),(6,1840.)] if acute else SEGMENTS
    if repeats<1 or (extreme_only and not acute):
        raise ValueError('Use positive repeats, and --acute for --extreme-only')
    speeds,delays = ((36,),(5,)) if extreme_only else ((25,36),range(len(DELAYS)))
    specs = [(s,start,v,d,i) for (s,start),v,d,i in product(segments,speeds,delays,range(repeats))
             if i==0 or d]
    roads = paths()
    grid = np.arange(0.,duration*14.+16.,.2)
    tables, ages = [], {}
    for s,start,v,d,i in specs:
        course = roads[s-1]
        tables.append(np.interp(start+grid,course['s'],course['curvature']))
        if (d,i) not in ages:
            schedule = DelaySchedule(Case(s,v,DELAYS[d],(seed+13*i,seed+994+19*i)))
            ages[d,i] = [schedule.current]+[schedule.advance(j) for j in range(1,round(duration/DT))]
    lag = np.stack([ages[d,i] for _,_,_,d,i in specs],axis=1)
    return specs,torch.tensor(np.stack(tables),dtype=torch.float32),torch.from_numpy(lag)


@torch.inference_mode()
def simulate(model,config,data):
    specs,roads,lag = data
    v = torch.tensor([q[2]/3.6 for q in specs],device=roads.device)
    n = len(specs)
    ids = torch.arange(n,device=v.device)
    low = v<8.
    params = response_parameters(config,v)
    linear = v.new_tensor(F25)
    look = v[:,None]*v.new_tensor(PREVIEW_S)
    scale = torch.from_numpy(SCALE).to(v.device)
    zero = v*0.
    s = y = psi = beta = r = wheel = last = yp = pp = zero
    buffer = v.new_zeros((n,MAX_DELAY+1,len(SCALE)))
    history = v.new_zeros((n,WINDOW,len(SCALE)))
    cmd = v.new_zeros((n,MAX_DELAY+1))
    trace = []
    def read_curve(pos):
        ix = pos.clamp(0.,roads.size(1)-1.01)
        start = ix.long()
        return torch.lerp(roads[ids[:,None],start],roads[ids[:,None],start+1],ix-start)
    for t,ages in enumerate(lag):
        ds,da = ages.T
        road = read_curve(s[:,None]/.2)[:,0]
        denom = (1.-y*road).clamp(.65,1.35)
        shift = (36.*road*psi/(denom+36.*road.square())).clamp(-2.,2.)
        pm = psi-road*shift
        ym = y+.5*road*denom*shift.square()
        k = read_curve((s[:,None]+shift[:,None]+look)/.2)
        row = torch.cat((torch.stack([ym,(ym-yp)/DT,pm,(pm-pp)/DT,beta,r,v,wheel,cmd[:,0]],1),k),1)/scale
        yp,pp=ym,pm
        buffer = buffer.roll(1,1)
        buffer[:,0]=row
        if t==0:
            buffer[:]=row[:,None]
        current = buffer[ids,ds]
        current[:,8]=row[:,8]
        history=history.roll(-1,1)
        history[:,-1]=current
        if t==0:
            history[:]=current[:,None]
        du = model(history)[0].tanh()*DELTA_LIMIT
        cmd=cmd.roll(1,1)
        cmd[:,0]=(cmd[:,1]+du).clamp(-STEER_LIMIT,STEER_LIMIT)
        applied = cmd[ids,da]
        nb,nr,wheel = response(params,beta,r,applied,last)
        lb,lr = (torch.stack((beta,r,torch.deg2rad(applied),torch.deg2rad(last)),1)@linear).T
        nb,nr,wheel = torch.where(low,lb,nb),torch.where(low,lr,nr),torch.where(low,applied,wheel)
        rate = .5*(r+nr)
        vy = v*torch.tan(.5*(beta+nb))+1.05*rate
        progress = ((v*torch.cos(psi)-vy*torch.sin(psi))/denom).clamp(0.,14.)
        dpsi = rate-progress*road
        angle = psi+DT*.5*dpsi
        dy = v*torch.sin(angle)+vy*torch.cos(angle)
        s,y,psi = s+DT*progress,y+DT*dy,psi+DT*dpsi
        beta,r,last = nb,nr,applied
        trace.append(torch.stack([ym,du,pm],dim=1))
    return torch.stack(trace).cpu().numpy()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models',nargs='+',type=Path)
    parser.add_argument('--fit',type=Path,required=True)
    parser.add_argument('--device',default='cpu',choices=('cpu','cuda'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=80971)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--acute',action='store_true')
    parser.add_argument('--extreme-only',action='store_true',
                        help='With --acute, restrict screening to 36 km/h and 10-15 steps on both channels.')
    args=parser.parse_args()
    torch.set_num_threads(2)
    config = json.loads(args.fit.read_text())
    data = setup(args.seed,args.repeats,29 if args.acute else 40,args.acute,args.extreme_only)
    data = data[0],data[1].to(args.device),data[2].to(args.device)
    results = []
    for path in args.models:
        trace = simulate(load(path,'student',args.device),config,data)
        for j,(scene,start,v,d,i) in enumerate(data[0]):
            length = 195. if args.acute else 272.
            e,du,ang = trace[:round(length/(v/3.6)/DT),j].T
            results.append(dict(model=str(path),scene=scene,start=start,speed=v,delay=d,
                                seed=args.seed+13*i,failed=int(max(abs(e))>6. or max(abs(ang))>np.pi/3),
                                rmse=float(np.mean(e**2)**.5),peak=float(max(abs(e))),
                                exceed1=float(np.mean(abs(e)>1.)),rms_increment=float(np.mean(du**2)**.5)))
        rows = results[-len(data[0]):]
        print(json.dumps(dict(model=str(path),sha256=digest(path),n=len(rows),
                              lost=sum(r['failed'] for r in rows),
                              rms=float(np.mean([r['rmse'] for r in rows])),
                              peak=max(r['peak'] for r in rows),
                              p95_peak=float(np.quantile([r['peak'] for r in rows],.95)),
                              exceed1=float(np.mean([r['exceed1'] for r in rows])),
                              smooth=float(np.mean([r['rms_increment'] for r in rows])))),flush=True)
        csv_write(args.output,results)


if __name__=='__main__':
    main()
