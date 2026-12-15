"""Batched approximate small-error screen, not a substitute for CarSim evaluation."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch

from .cli import load
from .protocol import DT, SCALE, OBS, WINDOW, STEER_LIMIT, DELTA_LIMIT, PREVIEW_S


@torch.no_grad()
def screen(student, ticks=600):
    cases = list(product((25,36), (0,5,9,12,15), (0,5,9,12,15), (-.4,.4)))
    speed, ds, da, y = np.array(cases).T.copy()
    speed /= 3.6
    n = len(cases)
    ids = np.arange(n)
    zero = np.zeros(n)
    r = beta = psi = dy = dpsi = last = zero
    history, samples, commands, errors = [], [], [], []
    for t in range(ticks):
        s = DT*t*speed
        preview = s[:,None]+speed[:,None]*PREVIEW_S
        k = .007*np.sin(.09*np.maximum(preview-40.,0.))
        row = np.column_stack((y,dy,psi,dpsi,beta,r,speed,last,last,k)).astype(np.float32)/SCALE
        samples.append(row)
        o = np.asarray(samples[-16:])[np.maximum(0,min(t,15)-ds.astype(int)),ids]
        o[:,8] = last_sent/STEER_LIMIT if t else 0.
        if t==0:
            history = [o]*(WINDOW-1)
        history.append(o)
        x = torch.from_numpy(np.stack(history[-WINDOW:],axis=1))
        inc = DELTA_LIMIT*student(x)[0].tanh().numpy()
        last_sent = np.clip((last_sent if t else zero)+inc,-STEER_LIMIT,STEER_LIMIT)
        commands.append(last_sent)
        last = np.where(t>=da,np.asarray(commands[-16:])[np.maximum(0,min(t,15)-da.astype(int)),ids],0.)
        nr = r+.46*(speed*np.tan(np.deg2rad(last))/(2.94+.0016*speed**2)-r)
        nb = beta+.5*((1.40-.006*speed**2)*nr/speed-beta)
        dpsi = .5*(r+nr)-speed*k[:,0]
        dy = speed*np.sin(psi+.5*(beta+nb+DT*dpsi))
        y, psi = y+DT*dy, psi+DT*dpsi
        r, beta = nr, nb
        errors.append(y)
    err = np.asarray(errors)
    result = np.max(np.abs(err[100:]),axis=0).reshape(2,5,5,2).max(-1)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models',type=Path,nargs='+')
    args = parser.parse_args()
    torch.set_num_threads(1)
    for f in args.models:
        print(f, 'approximate peak after 5s [25/36][sensor][actuator] lags 0,5,9,12,15')
        print(screen(load(f,'student')).round(3))
