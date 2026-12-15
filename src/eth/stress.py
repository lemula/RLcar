"""Fast batched screening on selected training-track windows; not a CarSim score."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path

import numpy as np
import torch

from .cli import load, csv_write
from .plant.trajectory_generation import generate_trajectory
from .protocol import DELAYS, DT, SCALE, PREVIEW_S, WINDOW, MAX_DELAY, STEER_LIMIT, DELTA_LIMIT

# Fitted on zero-delay C-Class data from tracks 1-6: y = [beta_next, r_next],
# x = [beta, r, applied, previous_applied]. Angles in radians, rates rad/s.
F25 = np.array([[.2222,-1.793],[.0656,.4487],[.1875,.9056],[.0843,1.3476]])
F36 = np.array([[.8006,-.7632],[-.046,.363],[.1642,1.2321],[.0712,1.1496]])


def config(repeats, seed):
    windows = ((2,0.),(4,60.),(5,0.),(5,2900.),(6,830.),(6,1770.),(6,3550.))
    with redirect_stdout(StringIO()):
        tracks = {i: generate_trajectory(i,x_res=.1) for i in (2,4,5,6)}
    cases = list(product(windows,(25,36),(0,4,5),range(repeats)))
    route, speed, delay, rep = zip(*cases)
    grid = np.arange(0.,500.,.1)
    table = np.array([np.interp(grid+s,tracks[i]['s'],tracks[i]['curvature']) for i,s in route])
    rng = np.random.default_rng(seed)
    bounds = np.array(DELAYS)[list(delay)]
    age = [bounds[:,::2]]
    for t in range(999):
        if t%12==0:
            targets = rng.integers(bounds[:,::2],bounds[:,1::2]+1)
        age.append(np.minimum(age[-1]+1,targets))
    return table,np.array(speed)/3.6,np.array(delay),np.array(age)


@torch.no_grad()
def simulate(student, setup):
    roadmap,v,delay,age = setup
    n = len(v)
    ids = np.arange(n)
    matrices = np.where((v<8.)[:,None,None],F25,F36)
    future = v[:,None]*PREVIEW_S
    zero = np.zeros(n)
    s = y = psi = r = beta = dy = dh = last = zero
    buffer = np.zeros((n,MAX_DELAY+1,len(SCALE)),np.float32)
    history = np.zeros((n,WINDOW,len(SCALE)),np.float32)
    cmd = np.zeros((n,MAX_DELAY+1))
    trace = []
    for t in range(len(age)):
        ds,da = age[t].T
        pos = ((s[:,None]+future)*10.).clip(0.,roadmap.shape[1]-1.1)
        ix = pos.astype(int)
        k = roadmap[ids[:,None],ix]*(1.-(pos-ix))+roadmap[ids[:,None],ix+1]*(pos-ix)
        row = np.column_stack((y,dy,psi,dh,beta,r,v,last,cmd[:,0],k)).astype(np.float32)/SCALE
        buffer = np.roll(buffer,1,axis=1)
        buffer[:,0] = row
        if t==0:
            buffer[:] = row[:,None]
        current = buffer[ids,ds]
        current[:,8] = row[:,8]
        history = np.roll(history,-1,axis=1)
        history[:,-1] = current
        if t==0:
            history[:] = current[:,None]
        inc = student(torch.from_numpy(history))[0].tanh().numpy()*DELTA_LIMIT
        cmd = np.roll(cmd,1,axis=1)
        cmd[:,0] = (cmd[:,1]+inc).clip(-STEER_LIMIT,STEER_LIMIT)
        applied = cmd[ids,da]
        x = np.column_stack((beta,r,np.deg2rad(applied),np.deg2rad(last)))
        nb, nr = np.einsum('ni,nij->nj',x,matrices).T
        progress = (v*np.cos(psi+beta)/(1.-k[:,0]*y).clip(.65,1.35)).clip(0.,14.)
        dh = .5*(r+nr)-progress*k[:,0]
        dy = v*np.sin(psi+.5*(beta+nb+DT*dh))
        y,psi,s = y+DT*dy, psi+DT*dh, s+DT*progress
        last,beta,r = applied,nb,nr
        trace.append(np.where(t*DT*v<330.,y,np.nan))
    return np.stack(trace)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('models',type=Path,nargs='+')
    p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--seed',type=int,default=206)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    setup = config(args.repeats,args.seed)
    results=[]
    for f in args.models:
        e = simulate(load(f,'student'),setup)
        out = dict(model=str(f))
        for d in (0,4,5):
            sample = e[:,setup[2]==d]
            out[f'rms_{d}'] = round(float(np.sqrt(np.nanmean(sample**2))),3)
            out[f'peak_{d}'] = round(float(np.nanmax(abs(sample))),3)
        print(out,flush=True)
        results.append(out)
    if args.output:
        csv_write(args.output,results)
