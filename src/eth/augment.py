"""Batched approximate bicycle roll-ins for training augmentation only (no CarSim claims)."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import torch

from .cli import csv_write, load, status, write_json
from .drive import manifest
from .plant.trajectory_generation import generate_trajectory
from .protocol import DELAYS, DELTA_LIMIT, DT, MAX_DELAY, PREVIEW_S, SCALE, STEER_LIMIT, WINDOW


def curvature_profiles(rng, n, ticks, speed):
    # Known reference geometry only. Half the batches use smooth synthetic bends.
    with redirect_stdout(StringIO()):
        tracks = [generate_trajectory(i, x_res=.1) for i in range(1,7)]
    values = []
    t = np.arange(ticks)[:,None]*DT + np.array(PREVIEW_S)
    for i in range(n):
        s = t*speed[i]
        if i%2:
            a = rng.choice([.002,.006,.015,.025,.04])
            b = rng.choice([.04,.08,.12,.2])
            c = a*np.sin(s*b+rng.uniform(-3.,3.))
            if i%5==0:
                c = np.zeros_like(s)
        else:
            path = tracks[rng.choice(6,p=[.05,.1,.1,.2,.25,.3])]
            start = rng.uniform(0., path['s'][-1]-s.max())
            c = np.interp(s+start,path['s'],path['curvature'])
        values.append(c)
    return np.stack(values, axis=1)


@torch.no_grad()
def generate(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    meta = manifest(args)
    meta.update(simulator='approximate-bicycle', training_only=True)
    meta['args'].update(collect=True, label='teacher', scenes=[1,2,3,4,5,6])
    write_json(out/'manifest.json',meta)
    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(3)
    student = load(args.student,'student')
    teacher = load(args.teacher,'teacher')
    n = args.batch
    ids = np.arange(n)
    speed = rng.choice([25.,36.], n, p=[.35,.65])/3.6
    k = curvature_profiles(rng,n,args.ticks,speed)
    latency = np.array(DELAYS)[rng.choice(6,n,p=[.10,.10,.08,.10,.12,.50])]
    latency[::9] = 15
    lag = latency[:,::2].copy()
    base = (2.94+.0016*speed**2)*rng.uniform(.97,1.05,n)
    gain = rng.uniform(.36,.58,n)
    blend = rng.choice([0.,.05,.2,.4,.7],n,p=[.4,.15,.2,.15,.1])
    amplitude = rng.choice([0.,.015,.05,.15],n)
    y = rng.normal(0.,.28,n)
    psi = rng.normal(0.,.035,n)
    r = beta = dy = dpsi = wheel = np.zeros(n)
    queue = np.zeros((n,MAX_DELAY),np.float32)
    sensor = np.zeros((n,MAX_DELAY+1,len(SCALE)),np.float32)
    history = np.zeros((n,WINDOW,len(SCALE)),np.float32)
    alive = np.ones(n,dtype=bool)
    saved, rows = [], []
    for tick in range(args.ticks):
        if tick:
            if (tick-1)%12==0:
                target = rng.integers(latency[:,::2],latency[:,1::2]+1)
            lag = np.minimum(lag+1,target)
        ds, da = lag.T
        now = np.column_stack((y,dy,psi,dpsi,beta,r,speed,wheel,queue[:,0],k[tick])).astype(np.float32)/SCALE
        sensor[:,1:] = sensor[:,:-1].copy()
        sensor[:,0] = now
        if tick==0:
            sensor[:] = now[:,None,:]
        current = sensor[ids,ds]
        current[:,8] = now[:,8]
        if tick==0:
            history[:] = current[:,None,:]
        history = np.roll(history,-1,axis=1)
        history[:,-1] = current
        priv = np.column_stack((now[:,:8],now[:,9:],queue/STEER_LIMIT,da/MAX_DELAY)).astype(np.float32)
        expert = DELTA_LIMIT*teacher(torch.from_numpy(current),torch.from_numpy(priv))[0].tanh().numpy()
        prediction = DELTA_LIMIT*student(torch.from_numpy(history))[0].tanh().numpy()
        alive &= (np.abs(y)<3.) & (np.abs(psi)<.55)
        if alive.any():
            saved.append((history[alive], current[alive], priv[alive]))
        # The guide intervenes only in this augmentation environment.
        mix = np.maximum(blend,np.clip((abs(y)-.65)/1.,0.,1.))
        inc = np.clip((1.-mix)*prediction+mix*expert+amplitude*rng.normal(size=n),-DELTA_LIMIT,DELTA_LIMIT)
        sent = np.clip(queue[:,0]+inc,-STEER_LIMIT,STEER_LIMIT)
        wheel = np.where(da==0,sent,queue[ids,da-1])
        queue = np.roll(queue,1,axis=1)
        queue[:,0] = sent
        nr = r+gain*(speed*np.tan(np.deg2rad(wheel))/base-r)
        nb = beta+.5*((1.40-.006*speed**2)*nr/speed-beta)
        dpsi = .5*(r+nr)-speed*k[tick,:,0]
        dy = speed*np.sin(psi+.5*(beta+nb+DT*dpsi))
        y, psi = y+DT*dy, psi+DT*dpsi
        r, beta = nr, nb
        if (tick+1)%40==0 or tick+1==args.ticks:
            if not saved:
                break
            h,c,p = (np.concatenate(items) for items in zip(*saved))
            np.savez_compressed(out/f'data_{len(rows):04d}.npz',history=h,current=c,privileged=p)
            rows.append(dict(scene=-1,steps=len(c),tick=tick+1,alive=int(alive.sum())))
            saved.clear()
    csv_write(out/'summary.csv',rows)
    status(out,'complete',completed=len(rows),samples=sum(x['steps'] for x in rows),simulator='approximate-bicycle')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--student',type=Path,required=True)
    parser.add_argument('--teacher',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--batch',type=int,default=512)
    parser.add_argument('--ticks',type=int,default=240)
    parser.add_argument('--seed',type=int,required=True)
    generate(parser.parse_args())
