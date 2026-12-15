"""CarSim asymmetric PPO refinement of a previously distilled student."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from .carsim import CarSim
from .cli import Curriculum, LOCAL_SIMFILE, collect_ppo, digest, load, save, status, write_json
from .drive import manifest
from .learning import VALUE_SCALE, ppo_update
from .plant import carsim_backend, trajectory_generation
from .protocol import Case, DELAYS, RewardWeights


class TurnCurriculum:
    """Alternate the regular balanced curriculum with a turn and recovery segment."""

    def __init__(self,seed,delays):
        self.normal = Curriculum(seed,range(1,7),(25,36),delays)
        self.rng = np.random.default_rng(seed+9087)
        self.delays = tuple(delays)
        self.courses = {}
        with redirect_stdout(StringIO()):
            for scene in (5,6):
                course = trajectory_generation.generate_trajectory(scene,x_res=.1)
                scores = np.abs(course['curvature'])**3
                self.courses[scene] = course['s'],np.cumsum(scores/scores.sum())
        self.count = 0

    def next(self):
        self.count+=1
        if self.count%2:
            return self.normal.next()
        scene = int(self.rng.choice([5,6],p=(.4,.6)))
        speed = int(self.rng.choice([25,36],p=(.35,.65)))
        delay = self.delays[self.rng.integers(len(self.delays))]
        seeds = tuple(map(int,self.rng.integers(10_000,2**31,size=2)))
        stations,cdf = self.courses[scene]
        j = min(len(stations)-1,int(np.searchsorted(cdf,self.rng.random())))
        length = 180.
        start = float(np.clip((stations[j]-self.rng.uniform(45.,85.))/(stations[-1]-length),0.,1.))
        return Case(scene,speed,delay,seeds,start_fraction=start,segment_m=length)


class StudentPPO(nn.Module):
    def __init__(self, student, critic, log_std):
        super().__init__()
        self.student = student
        self.critic = critic
        self.log_std = nn.Parameter(torch.tensor(float(log_std)))

    def forward(self, history, privileged):
        # Never expose privileged observations to the controller.
        return self.student(history)

    def value(self, history, privileged):
        return VALUE_SCALE*self.critic(torch.cat([history[:,-1],privileged],dim=-1)).squeeze(-1)

    def distribution(self, mean):
        return Normal(mean,self.log_std.clamp(-4.,0.).exp())


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'manifest.json',manifest(args))
    model = StudentPPO(load(args.student,'student'),load(args.teacher,'teacher').critic,args.log_std).train()
    anchor = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam([
        dict(name='policy',params=[*model.student.parameters(),model.log_std],lr=args.lr),
        dict(name='critic',params=model.critic.parameters(),lr=args.critic_lr)])
    rng = np.random.default_rng(args.seed+101)
    delays = [DELAYS[d] for d in args.delays]
    curriculum = (TurnCurriculum(args.seed,delays) if args.focus_corners
                  else Curriculum(args.seed,range(1,7),(25,36),delays))
    obs = None
    coverage, outcomes = Counter(), Counter()
    with CarSim(carsim_backend,trajectory_generation,LOCAL_SIMFILE,out/'plant',RewardWeights()) as env, (
            out/'updates.jsonl').open('x') as log:
        for start in range(0,args.steps,args.rollout):
            n = min(args.rollout,args.steps-start)
            obs,data,reward,counts,reasons = collect_ppo(
                env,model,obs,curriculum,n,history_policy=True,gae_lambda=args.gae_lambda)
            coverage.update(counts)
            outcomes.update(reasons)
            m = ppo_update(model,optimizer,data,'cpu',rng,epochs=args.epochs,
                           anchor=anchor,anchor_weight=args.anchor_kl)
            step = start+n
            m.update(steps=step,reward_mean=reward,outcomes=dict(reasons),log_std=float(model.log_std.detach()))
            log.write(json.dumps(m,allow_nan=False)+'\n')
            log.flush()
            status(out,'student_ppo',**m)
            if step==args.steps or step%(8*args.rollout)==0:
                name = 'final_model.pt' if step==args.steps else f'model_{step}.pt'
                save(out/name,model.student,'student',steps=step,teacher_sha256=digest(args.teacher),
                     init_sha256=digest(args.student))
    status(out,'complete',steps=args.steps,coverage=dict(coverage),outcomes=dict(outcomes),
           checkpoint_sha256=digest(out/'final_model.pt'))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--student',type=Path,required=True)
    p.add_argument('--teacher',type=Path,required=True,help='Use only critic initialization')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=9201)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--focus-corners',action='store_true')
    p.add_argument('--gae-lambda',type=float,default=.95,help='GAE trace decay; gamma remains 0.99')
    p.add_argument('--rollout',type=int,default=2048)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--lr',type=float,default=2e-6)
    p.add_argument('--critic-lr',type=float,default=1e-4)
    p.add_argument('--log-std',type=float,default=-3.8)
    p.add_argument('--anchor-kl',type=float,default=.5)
    p.add_argument('--delays',type=int,nargs='+',choices=range(6),default=list(range(6)))
    params = p.parse_args()
    if min(params.steps,params.rollout,params.epochs)<1 or not -4<=params.log_std<=0:
        p.error('Invalid steps, batch or log std')
    if not 0. <= params.gae_lambda <= 1.:
        p.error('GAE lambda must be between zero and one')
    run(params)
