"""Training-only diagonal cross-entropy search along delayed actor weight directions.

Each trial is evaluated on the same freshly sampled development batch. After
selection the changes are folded into a vanilla Student; no wrapper is deployed.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from .cli import digest,load,save,status,write_json
from .corner_screen import simulate
from .drive import manifest
from .protocol import DT,MAX_DELAY,OBS
from .refine import paths,sample,add_recovery_cases,shifted_targets


def maps(params):
    # Direct and history branches can learn distinct responses to curvature
    # contrasts. These matrices act on normalized row vectors, x @ matrix.
    n = len(params)
    a = torch.eye(OBS,device=params.device,dtype=params.dtype).repeat(n,1,1)
    g = params.T
    for i,scale in [(0,.045*g[6]),(1,.045*g[6]),(2,.04*g[7]),(3,.04*g[7]),
                    (4,.035*g[8]),(5,.035*g[8])]:
        a[:,i,i] += scale
    a[:,7,7] += .04*g[9]
    a[:,8,7] -= .04*g[9]
    for j in range(9,14):
        a[:,j,j] += .055*g[0]
    history=a.clone()
    for mat,i,j,amount in [(history,13,12,.12*g[1]),(history,13,11,.06*g[2]),
                           (a,13,12,.18*g[3]),(a,10,9,.1*g[4]),(a,10,13,-.07*g[5])]:
        mat[:,i,i] += amount
        mat[:,j,i] -= amount
    if len(g)==18:
        # Additional directions for the hard-example run. The last preview
        # difference is already present in the two network input projections.
        a[:,8,8]+=.022*g[12]
        history[:,8,8]+=.028*g[13]
        a[:,7,7]+=.04*g[14]
        for mat,col,weight in [(a,8,.035*g[15]),(history,3,.04*g[16]),(a,2,.09*g[17])]:
            mat[:,13,col]+=weight
            mat[:,12,col]-=weight
    return history,a,1.+.045*g[10],.008*g[11]


class Population:
    def __init__(self,student,params,count):
        self.student=student
        self.transforms=[x.repeat_interleave(count,0) for x in maps(params)]

    def __call__(self,x):
        hist,current,gain,shift=self.transforms
        y=x.bmm(hist)
        y[:,-1:]=x[:,-1:].bmm(current)
        mean,z=self.student(y)
        return gain*mean+shift,z


@torch.no_grad()
def folded(student,params):
    m=deepcopy(student).eval()
    m.gru.flatten_parameters()
    h,a,g,b=(v[0] for v in maps(params[None]))
    conv=m.convs[0].weight
    conv.copy_(torch.einsum('oik,ji->ojk',conv,h))
    head=m.actor[0].weight[:,:OBS]
    head.copy_(head@a.T)
    m.actor[-1].weight.mul_(g)
    m.actor[-1].bias.mul_(g).add_(b)
    return m


def scenarios(rng,roads,batch,ticks,count,device):
    # One third high-risk turn entries, the rest ordinary and mixed recovery
    # data. Generate new profiles, never read evaluation traces or route 7.
    n=batch//3
    data=sample(rng,roads,batch,ticks,'cpu',True,True)
    add_recovery_cases(rng,roads,data,long_approach=True,mixed_lag=True)
    v,curves,ages=(data[j].numpy() for j in [0,1,-1])
    v[-n:]=10.*rng.uniform(.995,1.005,n)
    approach=rng.uniform(94.,min(ticks-80.,238.),n)
    grid=np.arange(curves.shape[1])*.2
    for i in range(n):
        route,at=[(6,1895.),(6,1125.),(5,3159.)][rng.choice(3,p=[.75,.15,.10])]
        path=roads[route-1]
        sign=-1. if rng.random()<.3 else 1.
        s=at+grid-approach[i]*DT*v[i-n]
        curves[i-n]=sign*np.interp(s,path['s'],path['curvature'])
    ages[0,-n:]=10
    stress=rng.random(n)<.5
    sustained=np.column_stack([rng.integers(14,16,n),np.full(n,MAX_DELAY)])
    for t in range(1,ticks):
        if (t-1)%12==0:
            new=rng.integers(10,16,size=(n,2))
            targets=shifted_targets(new,stress,t-approach,sustained)
        ages[t,-n:]=np.minimum(ages[t-1,-n:]+1,targets)
    specs=[(None,None,float(speed)*3.6,None,None) for speed in v]*count
    return (specs,data[1].to(device).repeat(count,1),data[-1].to(device).repeat(1,count,1))


def mine(model,cfg,pool,batch,count):
    # Rank freshly generated training entries by this iteration's policy.
    # Keep half the batch unselected so ordinary tracking still matters.
    specs,roads,lag=pool
    peak=np.abs(simulate(model,cfg,pool)[:,:,0]).max(0)
    n=batch//2
    # sample() leaves the middle portion unrestricted; the two ends
    # of the pool are used for recovery and high-delay turn approaches.
    offset=3*len(specs)//8
    general=offset+np.arange(n)
    priority=np.nan_to_num(peak,nan=-1.)
    priority[general]=-np.inf
    hard=np.argsort(-priority,kind='stable')[:batch-n]
    chosen=np.r_[general,hard]
    idx=torch.as_tensor(chosen,device=roads.device)
    return ([specs[i] for i in chosen]*count,roads[idx].repeat(count,1),lag[:,idx].repeat(1,count,1))


def costs(trace,params,batch,conserve=False):
    # Use finite costs for an unstable simulation so that it cannot win.
    z=trace.reshape(len(trace),len(params),batch,3)
    valid=np.isfinite(z).all((0,2,3))
    e,du,ang=np.moveaxis(np.nan_to_num(z,nan=50.).clip(-50.,50.),-1,0)
    peak=np.max(abs(e),0)
    rms=np.sqrt(np.mean(e**2,0))
    turn=np.sqrt(np.mean(du**2,0))
    bad=(peak>6.) | (np.max(abs(ang),0)>np.pi/3)
    n=batch//3
    loss=rms+.45*turn+.12*peak
    score=loss[:,:-n].mean(1)+.45*loss[:,-n:].mean(1)
    score+=.5*(np.maximum(peak-4.,0.)**2).mean(1)+2.*bad.mean(1)
    if conserve:
        # Give the unmined half an independent voice; discourage regressions
        # relative to the original checkpoint on the very same random entries.
        regular=slice(0,batch//2)
        excess=np.maximum(rms[:,regular]-1.05*rms[1,regular]-.02,0.)
        score+=2.4*loss[:,regular].mean(1)+1.2*excess.mean(1)
        score+=.9*np.maximum(peak-5.3,0.).mean(1)
    score+=.008*np.square(params).mean(1)
    return np.where(valid,score,1.e6),bad.sum(1),rms.mean(1),peak.max(1)


def run(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    cfg=json.loads(args.plant_fit.read_text())
    if not cfg['training_only']:
        raise ValueError('Expected training-only plant')
    rng=np.random.default_rng(args.seed)
    student=load(args.student,'student',args.device).requires_grad_(False)
    courses=paths()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'manifest.json',dict(**manifest(args),training_only=True,simulator='identified'))
    mu=np.zeros(18 if args.mine else 12)
    sd=np.full(len(mu),.5 if args.mine else .65)
    k=args.population//4
    with (out/'updates.jsonl').open('x') as log:
        for step in range(1,args.updates+1):
            noise=rng.normal(size=(args.population//2-1,len(mu)))
            points=np.vstack([mu,0.*mu,mu+sd*noise,mu-sd*noise]).clip(-3.,3.)
            p=torch.as_tensor(points,device=args.device,dtype=torch.float32)
            if args.mine:
                pool=scenarios(rng,courses,4*args.batch,336,1,args.device)
                data=mine(folded(student,p[0]),cfg,pool,args.batch,len(p))
            else:
                data=scenarios(rng,courses,args.batch,336,len(p),args.device)
            result=simulate(Population(student,p,args.batch),cfg,data)
            score,lost,rms,peak=costs(result,points,args.batch,args.conserve)
            if score[1]>=1.e6:
                raise FloatingPointError('Nonfinite reference policy')
            elites=points[score.argsort()[:k]]
            mu=.35*mu+.65*elites.mean(0)
            sd=np.clip(.65*sd+.35*elites.std(0),.09,.8)
            row=dict(update=step,prior=float(score[1]),cost=float(score[0]),
                     mean_rmse=float(rms[0]),peak=float(peak[0]),lost=int(lost[0]),
                     params=mu.tolist(),std=sd.tolist())
            log.write(json.dumps(row,allow_nan=False)+'\n')
            log.flush()
            if step%5==0 or step in (1,args.updates):
                status(out,'fitting',**{k:v for k,v in row.items() if k not in ('params','std')})
            if step%10==0 or step==args.updates:
                model=folded(student,p.new_tensor(mu))
                name='final_model.pt' if step==args.updates else f'model_{step}.pt'
                save(out/name,model,'student',updates=step,init_sha256=digest(args.student),search=mu.tolist())
    status(out,'complete',updates=args.updates,checkpoint_sha256=digest(out/'final_model.pt'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--student',type=Path,required=True)
    p.add_argument('--plant-fit',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--mine',action='store_true')
    p.add_argument('--conserve',action='store_true')
    p.add_argument('--updates',type=int,default=50)
    p.add_argument('--population',type=int,default=20)
    p.add_argument('--batch',type=int,default=96)
    p.add_argument('--seed',type=int,default=734399)
    args=p.parse_args()
    if args.conserve and not args.mine:
        p.error('--conserve requires --mine')
    if args.batch<12 or args.updates<1 or args.population<8 or args.population%2:
        p.error('Use an even population >=8, a batch >=12 and positive updates')
    run(args)
