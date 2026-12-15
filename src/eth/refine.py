"""Auxiliary multi-step distillation on a randomized differentiable bicycle.

Never used for scoring. Only the unmodified 16 x 14 student is exported.
"""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json

import numpy as np
import torch
from torch.nn import functional as F

from .cli import load, save, digest, status, write_json
from .drive import manifest
from .stress import F25, F36
from .plant.trajectory_generation import generate_trajectory
from .protocol import DT, DELAYS, DELTA_LIMIT, MAX_DELAY, PREVIEW_S, SCALE, STEER_LIMIT, WINDOW


def paths():
    with redirect_stdout(StringIO()):
        return [generate_trajectory(i,x_res=.1) for i in range(1,7)]


def sample(rng, courses, n, ticks, device, corners=False, balanced=False):
    # Match the 12-tick hold and no-packet-reordering rule in DelaySchedule.
    ranges = np.array(DELAYS)[rng.choice(6,n,p=(.15,.12,.08,.1,.17,.38))]
    ranges[::11] = 15
    if balanced:
        ranges[1::5] = 0
        ranges[::13] = 15
    bounds = ranges[:,::2], ranges[:,1::2]
    lag = [bounds[0]]
    for t in range(ticks-1):
        if t%12==0:
            target = rng.integers(bounds[0],bounds[1]+1)
        lag.append(np.minimum(lag[-1]+1, target))
    speed = rng.choice([25.,36.], n, p=[.4,.6])/3.6*rng.uniform(.985,1.015,n)
    time = np.arange(ticks)[:,None]*DT+np.asarray(PREVIEW_S)
    if corners:
        # A distance grid, not a prescribed time progression. Reserve space for preview.
        grid = np.arange(0.,ticks*DT*14.+14.,.2)
    bends = []
    for i,v in enumerate(speed):
        s = grid if corners else time*v
        if corners and i%4==0:
            path = courses[5 if i%8==0 else 4]
            weights = path['curvature']**2
            j = rng.choice(len(weights),p=weights/weights.sum())
            if balanced and i%8==0 and rng.random()<.65:
                # Stress regions observed in development logs, not the holdout.
                j = int(np.searchsorted(path['s'],rng.choice([980.,1915.,3697.])))
            start = np.clip(path['s'][j]-rng.uniform(.25,.72)*v*ticks*DT,0.,path['s'][-1]-s.max())
            k = rng.choice([-1.,1.])*np.interp(start+s,path['s'],path['curvature'])
        elif i%6==0:
            k = np.zeros_like(s)
        elif i%3==1:
            k = rng.uniform(.001,.03)*np.sin(s*rng.uniform(.06,.2)+rng.uniform(-3.,3.))
        else:
            path = courses[rng.choice(6,p=(.05,.1,.1,.15,.25,.35))]
            start = rng.uniform(0.,path['s'][-1]-s.max())
            if i%2==0:
                j = rng.choice(len(path['s']),p=abs(path['curvature'])/abs(path['curvature']).sum())
                start = np.clip(path['s'][j]-rng.uniform(.2,.9)*s.max(),0.,path['s'][-1]-s.max())
            k = rng.choice([-1.,1.])*np.interp(start+s,path['s'],path['curvature'])
        bends.append(k)
    data = [speed, np.stack(bends,axis=0 if corners else 1), rng.normal(0.,.25,n),rng.normal(0.,.028,n),
            rng.uniform(.96,1.05,n)*(2.94+.0016*speed**2),rng.uniform(.36,.59,n),
            rng.normal(0.,.012,size=(ticks,n)),rng.uniform(.01,.1,n)]
    return [torch.as_tensor(x,dtype=torch.float32,device=device) for x in data]+[
        torch.as_tensor(np.array(lag),device=device,dtype=torch.long)]


def timing_penalty(road,arrival,v):
    # Training labels only. A centered 15-tick curvature average matches
    # demonstrated steering through sharp bends. No preview is added to the actor.
    with torch.no_grad():
        x = F.pad(road.T[:,None,:],(7,7),mode='replicate')
        curve = F.avg_pool1d(x,15,stride=1)[:,0].T
        low = v<8.
        curve = torch.where(low,torch.cat([curve[:1],curve[:-1]],dim=0),curve)
        cap = torch.where(low,15.,17.)
        target = torch.rad2deg(torch.atan(torch.where(low,2.9,3.)*curve)).clamp(-cap,cap)
        strength = ((target.abs()-4.)/6.).clamp(0.,1.)
    return (strength*F.smooth_l1_loss(arrival/4.,target/4.,reduction='none')).mean()


def shifted_targets(new, stress, offset, sustained):
    """At a 12-tick refresh, condition sensor age first, then actuator age."""
    out = new.copy()
    earlier = stress & (offset >= -30.) & (offset < -6.)
    later = stress & (offset >= -13.) & (offset < 10.)
    out[earlier,0] = sustained[earlier,0]
    out[earlier & ~later,1] = np.minimum(out[earlier & ~later,1],13)
    out[later,1] = sustained[later,1]
    return out


def add_recovery_cases(rng,courses,data,anticipate=False,long_approach=False,mixed_lag=False,staggered=False):
    """Replace 3/8 of the batch with turn approaches, not a replay of one delay seed."""
    v,curves,y,psi,_,_,_,_,lag = data
    ticks,batch = lag.shape[:2]
    n = 3*batch//8
    if n<1 or ticks<160:
        raise ValueError('Use at least 160 control ticks and 3 samples')
    if long_approach and ticks<300:
        raise ValueError('Long approaches require at least 300 control ticks')
    if (mixed_lag or staggered) and (not long_approach or (mixed_lag and staggered)):
        raise ValueError('Choose one delay profile for long approaches')
    speed_probs = [.1,.9] if long_approach else [.2,.8]
    if mixed_lag:
        speed_probs = [.32,.68]
    if staggered:
        speed_probs = [.22,.78]
    speed = rng.choice([25.,36.],n,p=speed_probs)/3.6*rng.uniform(.99,1.01,n)
    probs = (.02,.1,.12,.06,.16,.54) if anticipate else (.04,.14,.18,.06,.22,.36)
    if long_approach:
        probs = (.04,.22,.19,.12,.13,.30) if mixed_lag else (.02,.06,.10,.03,.09,.70)
    if staggered:
        probs = (.03,.16,.09,.07,.11,.54)
    bounds = np.array(DELAYS)[rng.choice(6,n,p=probs)]
    lo,hi = bounds[:,::2],bounds[:,1::2]
    target = current = rng.integers(lo,hi+1)
    phase = rng.integers(0,12,n)
    if long_approach:
        # Randomize the preceding bend and the time of sustained lag. Only the
        # simulated delay queues see these labels, never the student's history.
        fraction = rng.uniform(.54,.74,n)
        fraction[:n//3] = rng.uniform(.30,.48,n//3)
        stress = (hi[:,1]==MAX_DELAY) & (rng.random(n)<.7)
        if staggered:
            center = ticks*fraction+rng.uniform(-4.,4.,n)
            sustained = np.column_stack((rng.integers(14,16,n),np.full(n,MAX_DELAY)))
        else:
            start = ticks*fraction-rng.uniform(19.,41.,n)
            stop = ticks*fraction+rng.uniform(2.,20.,n)
            sustained = np.column_stack((rng.integers(13,16,n),np.full(n,MAX_DELAY)))
    ages = []
    for t in range(ticks):
        if t%12==0:
            new = rng.integers(lo,hi+1)
            if long_approach:
                refresh = t+phase
                if staggered:
                    new = shifted_targets(new,stress,refresh-center,sustained)
                else:
                    hold = stress & (refresh>=start) & (refresh<stop)
                    new = np.where(hold[:,None],sustained,new)
        target = np.where(((t%12)==phase)[:,None],new,target)
        current = np.minimum(current+1,target)
        ages.append(current)
    grid = np.arange(curves.shape[1])*.2
    rows = []
    for i,velocity in enumerate(speed):
        scene,station = [(6,1895.),(6,1125.),(6,981.),(6,3673.),(5,3159.)][
            rng.choice(5,p=(.62,.15,.08,.07,.08))]
        path = courses[scene-1]
        approach = (fraction[i] if long_approach else rng.uniform(.32,.57))*velocity*ticks*DT
        stretch = rng.uniform(.98,1.025)
        s = station+(grid-approach)*stretch
        k = np.interp(s,path['s'],path['curvature'])*stretch
        rows.append(rng.choice([-1.,1.])*k)
    v[:n] = v.new_tensor(speed)
    curves[:n] = v.new_tensor(np.stack(rows))
    y[:n] = v.new_tensor(rng.uniform(-.65,.65,n))
    psi[:n] = v.new_tensor(rng.uniform(-.055,.055,n))
    lag[:,:n] = lag.new_tensor(np.stack(ages))


def rollout(student, teacher, data, demo_weight, corners=False, smooth=.02, calibrated=False, plant_fit=None, tail_weight=.6, recovery=False, anticipate=False, backprop_ticks=0):
    v, curves, y, psi, base, gain, noise, loss, lag = data
    if backprop_ticks and (not plant_fit or not recovery or not 2*MAX_DELAY+WINDOW<=backprop_ticks<=len(lag)):
        raise ValueError('Invalid auxiliary gradient block')
    n = len(v)
    device = v.device
    scale = torch.as_tensor(SCALE,device=device)
    ids = torch.arange(n,device=device)
    zero = torch.zeros_like(v)
    r = beta = dy = dpsi = wheel = zero
    cmd = [zero]*MAX_DELAY
    delayed, history, outcomes = [], [], []
    station = zero
    look = v[:,None]*v.new_tensor(PREVIEW_S)
    if calibrated:
        coeff = torch.where((v<8.)[:,None,None],v.new_tensor(F25),v.new_tensor(F36))
        calibrated_rows = ids%4 != 3
    if plant_fit:
        from .identify import response, response_parameters
        params = response_parameters(plant_fit,v)
        # Low speed already matches the measured response. At 36 km/h use
        # the nonlinear fit on most samples and keep the linear model on 1/8.
        fit_rows = (v>=8.) if recovery else (v>=8.) & (ids%8!=7)
        arrivals,reference,commands = [],[],[]
        arm = v.new_full(v.shape,1.05)
        prev_y,prev_psi = y,psi
    previous = zero
    for t in range(len(lag)):
        if backprop_ticks and t and t%backprop_ticks==0:
            # Keep the vehicle and every queued packet. Only bound the gradient
            # horizon through the simulated plant and recurrent observation windows.
            y,psi,r,beta,dy,dpsi,wheel,station,previous,prev_y,prev_psi = [
                x.detach() for x in (y,psi,r,beta,dy,dpsi,wheel,station,previous,prev_y,prev_psi)]
            cmd = [x.detach() for x in cmd[-MAX_DELAY:]]
            delayed = [x.detach() for x in delayed[-MAX_DELAY:]]
            history = [x.detach() for x in history[-WINDOW+1:]]
        ds, da = lag[t].unbind(-1)
        if corners:
            pos = ((station[:,None]+look)/.2).clamp(0.,curves.shape[1]-1.01)
            ix = pos.long()
            k = torch.lerp(curves.gather(1,ix),curves.gather(1,ix+1),pos-ix)
        else:
            k = curves[t]
        ym,pm = y,psi
        if plant_fit:
            # Approximate the heading-weighted local projection used by
            # CarSim. Keep the underlying Frenet state separate from sensors.
            road = k[:,0]
            denom = (1.-y*road).clamp(.65,1.35)
            shift = (36.*road*psi/(denom+36.*road.square())).clamp(-2.,2.)
            pm = psi-road*shift
            ym = y+.5*road*denom*shift.square()
            if t:
                dy,dpsi = (ym-prev_y)/DT,(pm-prev_psi)/DT
            prev_y,prev_psi = ym,pm
            pos = ((station[:,None]+shift[:,None]+look)/.2).clamp(0.,curves.shape[1]-1.01)
            ix = pos.long()
            k = torch.lerp(curves.gather(1,ix),curves.gather(1,ix+1),pos-ix)
        true = torch.cat((torch.stack([ym,dy,pm,dpsi,beta,r,v,wheel,cmd[-1]],dim=-1),k),dim=1)/scale
        delayed.append(true)
        if not t:
            delayed = [true]*(MAX_DELAY+1)
        stale = torch.stack(delayed[-MAX_DELAY-1:])[MAX_DELAY-ds,ids]
        current = torch.cat([stale[:,:8],true[:,8:9],stale[:,9:]],dim=1)
        history.append(current)
        if not t:
            history = [current]*WINDOW
        mu, z = student(torch.stack(history[-WINDOW:],dim=1))
        action = DELTA_LIMIT*mu.tanh()
        with torch.no_grad():
            queue = torch.stack(cmd[-MAX_DELAY:][::-1],dim=1)/STEER_LIMIT
            priv = torch.cat([true[:,:8],true[:,9:],queue,da[:,None]/MAX_DELAY],dim=1)
            target, label = teacher(current,priv)
            target = DELTA_LIMIT*target.tanh()
        sent = (cmd[-1]+(action+noise[t]).clamp(-DELTA_LIMIT,DELTA_LIMIT)).clamp(-STEER_LIMIT,STEER_LIMIT)
        cmd.append(sent)
        applied = torch.stack(cmd[-MAX_DELAY-1:])[MAX_DELAY-da,ids]
        if recovery:
            arrivals.append(applied)
            commands.append(sent)
            if anticipate:
                reference.append(road.detach())
        wheel = (1.-loss)*applied+loss*wheel
        nr = r+gain*(v*torch.tan(torch.deg2rad(wheel))/base-r)
        nb = beta+.5*((1.4-.006*v**2)*nr/v-beta)
        if calibrated:
            # Keep a fraction of the original bicycle rollouts for robustness.
            values = torch.stack([beta,r,torch.deg2rad(applied),torch.deg2rad(previous)],dim=1)
            nb_fit,nr_fit = (values[:, :, None]*coeff).sum(1).unbind(1)
            nb = torch.where(calibrated_rows,nb_fit,nb)
            nr = torch.where(calibrated_rows,nr_fit,nr)
            if plant_fit:
                nb2,nr2,wheel2 = response(params,beta,r,applied,previous)
                nb = torch.where(fit_rows,nb2,nb)
                nr = torch.where(fit_rows,nr2,nr)
                wheel = torch.where(fit_rows,wheel2,wheel)
            previous = applied
        if plant_fit:
            rate = .5*(r+nr)
            vy = v*torch.tan(.5*(beta+nb))+arm*rate
            progress = ((v*torch.cos(psi)-vy*torch.sin(psi))/denom).clamp(0.,14.)
            station = station+DT*progress
            dpsi = rate-progress*road
            angle = psi+.5*DT*dpsi
            dy = v*torch.sin(angle)+vy*torch.cos(angle)
        else:
            progress = v
            if corners:
                progress = (v*torch.cos(psi+beta)/(1.-y*k[:,0]).clamp(.65,1.35)).clamp(0.,14.)
                station = station+DT*progress
            dpsi = .5*(r+nr)-progress*k[:,0]
            dy = v*torch.sin(psi+.5*(beta+nb+DT*dpsi))
        y,psi = y+DT*dy, psi+DT*dpsi
        r,beta = nr,nb
        outcomes.append(torch.stack([y,psi,action,action-target,(z-label).square().mean(-1)],dim=1))
    err,ang,du,mimic,latent = torch.stack(outcomes).unbind(-1)
    def robust(x):
        return F.smooth_l1_loss(x,torch.zeros_like(x))
    task = robust(err/.35)+.35*robust(ang/.10)+smooth*robust(du)
    objective = task+demo_weight*robust(mimic)+.02*latent.mean()
    if calibrated:
        # At zero lag all current measurements are available. Retain the
        # teacher's direct corrections without requiring impossible delayed labels.
        direct = (lag[:,:,0]==0) & (lag[:,:,1]==0)
        objective = objective+1.2*robust(mimic*direct)+.08*robust(du[1:]-du[:-1])
    if plant_fit:
        # Penalize sustained excursions in the worst tenth of each window.
        tail = err.abs().topk(max(1,len(lag)//10),dim=0).values
        objective = objective + tail_weight*robust(tail/.7)
    if recovery:
        # Only the training simulator uses this soft cost. CarSim PPO still
        # receives the ordinary reward with the original hard command limits.
        arrival = torch.stack(arrivals)
        threshold = torch.where(v>8.,18.,21.)
        excess = torch.relu(torch.stack(commands).abs()-threshold)
        jumps = torch.relu(torch.diff(arrival,dim=0).abs()-2.)
        objective = objective+.18*robust(excess/3.)+.20*robust(jumps)
        if anticipate:
            guide = timing_penalty(torch.stack(reference),arrival,v)
            difficult = err.square().mean(0).add(1e-6).sqrt().topk(max(1,n//5)).values
            objective = objective+.65*guide+.24*robust(difficult/.7)
    metrics = torch.stack([task,err.square().mean().sqrt(),err.abs().max(),mimic.square().mean().sqrt()])
    return objective,metrics.detach()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--student',type=Path,required=True)
    p.add_argument('--teacher',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--updates',type=int,required=True)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--ticks',type=int,default=120)
    p.add_argument('--lr',type=float,default=.00012)
    p.add_argument('--corners',action='store_true')
    p.add_argument('--calibrated',action='store_true')
    p.add_argument('--smooth',type=float,default=.02)
    p.add_argument('--demo',type=float,default=.25)
    p.add_argument('--seed',type=int,default=907)
    p.add_argument('--device',default='cuda')
    p.add_argument('--plant-fit',type=Path)
    p.add_argument('--recovery',action='store_true')
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--anticipate',action='store_true')
    modes.add_argument('--long-approach',action='store_true')
    profiles = p.add_mutually_exclusive_group()
    profiles.add_argument('--mixed-lag',action='store_true')
    profiles.add_argument('--staggered',action='store_true')
    p.add_argument('--backprop-ticks',type=int,default=0,
                   help='Truncate the auxiliary dynamics gradient only; zero keeps the full horizon.')
    p.add_argument('--tail-weight',type=float,default=.6)
    args = p.parse_args()
    if (args.anticipate or args.long_approach) and not args.recovery:
        p.error('--anticipate and --long-approach require --recovery')
    if args.long_approach and args.ticks<300:
        p.error('--long-approach requires at least 300 ticks')
    if (args.mixed_lag or args.staggered) and not args.long_approach:
        p.error('Delay profiles require --long-approach')
    if args.backprop_ticks and not (args.recovery and 2*MAX_DELAY+WINDOW<=args.backprop_ticks<=args.ticks):
        p.error('Use --recovery and 46 or more ticks per gradient block, at most the rollout length')
    if args.recovery and not args.plant_fit:
        p.error('--recovery requires --plant-fit')
    plant_fit = None
    if args.plant_fit:
        if not args.corners or not args.calibrated or args.tail_weight < 0.:
            p.error('Identification requires --corners, --calibrated and nonnegative --tail-weight')
        plant_fit = json.loads(args.plant_fit.read_text())
        if not plant_fit['training_only']:
            p.error('Invalid training plant')
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    meta = manifest(args)
    meta.update(simulator='differentiable-bicycle',training_only=True)
    write_json(out/'manifest.json',meta)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)
    teacher = load(args.teacher,'teacher',args.device).requires_grad_(False)
    student = load(args.student,'student',args.device).train()
    opt = torch.optim.Adam(student.parameters(),lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.updates,eta_min=.08*args.lr)
    courses = paths()
    measures = []
    with (out/'updates.jsonl').open('x') as f:
        for step in range(1,args.updates+1):
            data = sample(rng,courses,args.batch,args.ticks,args.device,args.corners,args.calibrated)
            if args.recovery:
                add_recovery_cases(rng,courses,data,args.anticipate,args.long_approach,args.mixed_lag,args.staggered)
            opt.zero_grad(set_to_none=True)
            objective, metrics = rollout(student,teacher,data,args.demo,args.corners,args.smooth,args.calibrated,
                                         plant_fit,args.tail_weight,args.recovery,args.anticipate,args.backprop_ticks)
            objective.backward()
            norm = torch.nn.utils.clip_grad_norm_(student.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            measures.append(metrics)
            if step in (1,5,args.updates) or step%20==0:
                cost,rms,peak,action = torch.stack(measures).mean(0).tolist()
                measures.clear()
                report = dict(update=step,cost=cost,approx_rms=rms,mean_batch_max=peak,
                              imitation_rmse=action,grad_norm=float(norm))
                f.write(json.dumps(report,allow_nan=False)+'\n')
                f.flush()
                status(out,'refining',**report)
            if step%100==0 or step==args.updates:
                name = 'final_model.pt' if step==args.updates else f'model_{step}.pt'
                save(out/name,student,'student',updates=step,teacher_sha256=digest(args.teacher))
    status(out,'complete',updates=args.updates,checkpoint_sha256=digest(out/'final_model.pt'))


if __name__=='__main__':
    main()
