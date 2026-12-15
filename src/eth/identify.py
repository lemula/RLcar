"""Fit a training-only lateral response from demonstration transitions, never the test set."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .audit import read, require
from .cli import digest, write_json
from .protocol import FORMAT, MAX_DELAY, PRIV_SCALE, SCALE
from .stress import F25, F36


def collect(folders, speed):
    batches = []
    for folder in folders:
        cfg = json.loads((folder/'manifest.json').read_text())
        require(cfg['args']['collect'] and cfg['format']==FORMAT, 'Need v2 training data')
        for i, row in enumerate(read(folder/'summary.csv')):
            require(1<=int(row['scene'])<=6, 'No holdout in identification')
            if int(row['speed']) != speed:
                continue
            with np.load(folder/f'data_{i:04d}.npz') as f:
                obs = f['privileged'].astype(np.float64)*PRIV_SCALE
            require(len(obs)==int(row['steps']), 'Observation count mismatch')
            lag = np.rint(obs[:-1,-1]).astype(int)
            # The new command is first seen in the NEXT queue. With maximum
            # delay the oldest entry is evicted, so read it from the prior one.
            q = obs[:, -1-MAX_DELAY:-1]
            u = q[np.arange(1,len(obs)),lag.clip(0,MAX_DELAY-1)]
            u[lag==MAX_DELAY] = q[:-1,-1][lag==MAX_DELAY]
            require(np.max(np.abs(u-obs[1:,7]))<1., 'Command/wheel alignment mismatch')
            batches.append(np.column_stack((obs[:-1,4]*10,obs[:-1,5],u/20,np.r_[0.,u[:-1]]/20,
                                            obs[1:,4]*10,obs[1:,5],obs[1:,7]/20)))
    return np.vstack(batches)


def basis(data, knots, cap):
    u,last = data[:,2:4].T
    mid = (.5*(u+last)).clip(-cap,cap)
    rate = u-last
    ramps = np.sign(mid[:,None])*np.maximum(0.,abs(mid[:,None])-knots)
    return np.column_stack((data[:,:2],mid,rate,ramps,rate*mid**2))


def identify(data, speed, wide=False):
    knots = [.25,.4,.55,.7,.8 if speed==36 else .9]
    cap = .98 if speed==36 else 1.4
    if wide:
        knots = [.25,.4,.55,.7,.8,.9,1.,1.1,1.2,1.3,1.4]
        cap = 1.5  # Do not reuse the tire response cap for wheel feedback.
    x = basis(data,knots,cap)
    # Damped fit in small data regions near full steering lock.
    reg = np.diag([.0005]*4+[.01]*len(knots)+[.003])
    coef = np.linalg.solve(x.T@x+reg,x.T@data[:,4:])
    if wide:
        # Fit steering compliance around the received command. The wheel can
        # still follow a new command when lateral tire forces have saturated.
        prior=np.zeros(len(coef))
        prior[2:4]=[1.,.5]
        compliance=data[:,6]-data[:,2]
        coef[:,2]=prior+np.linalg.solve(x.T@x+2.*reg,x.T@compliance)
    radius = float(max(abs(np.linalg.eigvals(coef[:2,:2]))))
    require(radius < .98, 'Unstable response without control')
    return dict(knots=knots,cap=cap,coef=coef.tolist(),radius=radius,transitions=len(x))


def response_parameters(config, v):
    def select(key):
        return torch.stack([v.new_tensor(config[k][key]) for k in ['25','36']])[(v>=8.).long()]
    return select('knots'),select('cap'),select('coef')


def response(params, beta, r, applied, previous):
    knots,cap,coef = params
    mid = ((applied+previous)/40.).clamp(-cap,cap)
    rate = (applied-previous)/20.
    ramps = mid.sign()[:,None]*torch.relu(mid.abs()[:,None]-knots)
    x = torch.cat((torch.stack((beta*10,r,mid,rate),1),ramps,(rate*mid.square())[:,None]),1)
    nb,nr,wheel = (x[:,:,None]*coef).sum(1).unbind(1)
    return nb/10,nr,wheel*20


def compare(config, folders):
    # Replay the same open-loop CarSim steering sequence through both models.
    # The actual delayed samples provide the comparison targets, not training labels.
    results = {}
    for speed in (25,36):
        pairs = []
        for folder in folders:
            for f in folder.glob(f'*_s6_v{speed}_d*.csv'):
                rows = read(f)
                def arr(key):
                    return np.asarray([float(row[key]) for row in rows])
                u = arr('applied_deg')
                last = np.r_[0.,u[:-1]]
                actual = np.column_stack((arr('input_4'),arr('input_5')))*SCALE[4:6]
                steps = (np.arange(len(u))-arr('sensor_delay').astype(int)).clip(0)
                fit = config[str(speed)]
                old = F25 if speed==25 else F36
                new = np.asarray(fit['coef'])[:,:2]
                new[:,:] *= np.array([.1,1.])[None,:]
                new[0] *= 10.
                raw = np.column_stack((u*0,u*0,u/20,last/20))
                inputs = [np.deg2rad(np.column_stack((u,last)))@old[2:],
                          basis(raw,fit['knots'],fit['cap'])[:,2:]@new[2:]]
                errors = []
                for m,b in zip((old,new),inputs):
                    sim = np.zeros((len(u)+1,2))
                    for t,row in enumerate(b):
                        sim[t+1]=sim[t]@m[:2]+row
                    errors.append(sim[steps]-actual)
                pairs.append(np.column_stack(errors))
        if pairs:
            e = np.vstack(pairs)
            results[str(speed)] = dict(trajectories=len(pairs),observations=len(e),
                                       old_beta_yaw_rmse=np.sqrt(np.mean(e[:,:2]**2,0)).tolist(),
                                       fit_beta_yaw_rmse=np.sqrt(np.mean(e[:,2:]**2,0)).tolist())
    return results


def held_errors(fit,data):
    predictions=basis(data,fit['knots'],fit['cap'])@np.asarray(fit['coef'])
    error=(predictions-data[:,4:])*np.array([.1,1.,20.])
    result={}
    for key,mask in [('all',np.ones(len(data),bool)),('over20',np.abs(data[:,2])>1.)]:
        require(mask.any(),'No held high-steer measurements')
        rmse=np.sqrt(np.mean(error[mask]**2,axis=0))
        result[key]=dict(count=int(mask.sum()),beta_rad=rmse[0],yaw_radps=rmse[1],wheel_deg=rmse[2])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',type=Path,nargs='+',required=True)
    parser.add_argument('--check',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--wide-steer',action='store_true')
    parser.add_argument('--baseline',type=Path)
    parser.add_argument('--hold',type=Path)
    a=parser.parse_args()
    if (a.hold is None)!=(a.baseline is None):
        parser.error('Pass --hold and --baseline together')
    require(not a.output.exists(), 'Choose a new output')
    if a.hold:
        require(a.hold.resolve() not in [d.resolve() for d in a.train],'Evaluation leakage')
    cfg = {str(v):identify(collect(a.train,v),v,a.wide_steer) for v in (25,36)}
    if a.wide_steer:
        cfg['wide_steer']=True
    if a.hold:
        data=collect([a.hold],36)
        prev=json.loads(a.baseline.read_text())
        cfg['held36']=dict(folder=str(a.hold),manifest_sha256=digest(a.hold/'manifest.json'),
                           baseline_sha256=digest(a.baseline),prior=held_errors(prev['36'],data),
                           current=held_errors(cfg['36'],data))
        print(json.dumps(cfg['held36'],indent=2))
    cfg.update(train={str(p):digest(p/'manifest.json') for p in a.train},
               check={str(p):digest(p/'manifest.json') for p in a.check},
               diagnostics=compare(cfg,a.check),training_only=True,format=FORMAT)
    write_json(a.output,cfg)
    print(json.dumps(cfg['diagnostics'],indent=2))


if __name__=='__main__':
    main()
