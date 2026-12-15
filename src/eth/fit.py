"""Supervised initialization of a v2 teacher or distillation of its TCN-GRU student."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .cli import digest, load, save, status, write_json
from .drive import manifest
from .learning import Teacher, Student
from .mentor import advice
from .protocol import DELTA_LIMIT, FORMAT, OBS, PRIV, PRIV_SCALE, WINDOW
from .ref.ts_objectives import history_encoder_loss


def read_dataset(folder, kind):
    meta = json.loads((folder/'manifest.json').read_text())
    assert meta['format']==FORMAT and meta['args']['collect'] and 7 not in meta['args']['scenes']
    with (folder/'summary.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == json.loads((folder/'status.json').read_text())['completed']
    keys = ('current','privileged','target') if kind=='teacher' else ('history','privileged')
    if kind=='teacher':
        assert meta['args']['label']=='mentor'
    examples = []
    for i, row in enumerate(rows):
        if int(row['scene']) == 7:
            raise ValueError('Held-out track in training data')
        with np.load(folder/f'data_{i:04d}.npz') as data:
            features = tuple(data[k] for k in keys)
            assert len(features[0]) == int(row['steps'])
            assert np.array_equal(data['history'][:, -1], data['current'])
            examples.append(features)
    return [np.concatenate(x) for x in zip(*examples)]


def jitter(priv, rng, n):
    # Counterfactual labels from the same planner. Vary heading, offset, queue
    # and delay independently to break narrow correlations on centered laps.
    p = priv[rng.integers(len(priv), size=n)].copy()*PRIV_SCALE
    p[:, 0] += rng.normal(0., .28, n)
    p[:, 2] += rng.normal(0., .04, n)
    p[:, 4:6] += rng.normal(0., [.008, .04], (n,2))
    p[:, 13:28] += rng.normal(0., 1.1, (n,1))+rng.normal(0., .45, (n,15))
    p[:, 13:28] = p[:, 13:28].clip(-30.,30.)
    p[:, 28] = rng.integers(0, 16, n)
    p /= PRIV_SCALE
    return p, np.asarray([advice(row) for row in p], np.float32)


def fit(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    student = args.kind=='student'
    teacher_hash = digest(args.teacher) if args.teacher else None
    cfg = manifest(args)
    cfg['args']['datasets'] = list(map(str,args.datasets))
    cfg['data_manifest_hashes'] = [digest(folder/'manifest.json') for folder in args.datasets]
    write_json(out/'manifest.json', cfg)
    model = Student() if student else Teacher()
    if student:
        teacher = load(args.teacher, 'teacher', args.device).requires_grad_(False)
        model.actor.load_state_dict(teacher.actor.state_dict())
    if args.init:
        model = load(args.init, args.kind)
    model.to(args.device).train()
    sources = [read_dataset(folder, args.kind) for folder in args.datasets]
    sizes = [len(src[0]) for src in sources]
    starts = np.cumsum([0]+sizes[:-1])
    data = [np.concatenate(x) for x in zip(*sources)]
    del sources
    if not all(np.isfinite(x).all() for x in data):
        raise FloatingPointError('Nonfinite dataset')
    def tensor(x):
        return torch.as_tensor(x, device=args.device)
    if student:
        h, student_priv = map(tensor, data)
        assert h.shape[1:]==(WINDOW, OBS)
    else:
        obs, p, a = data
        if args.extra:
            extra_p, extra_a = jitter(p, rng, args.extra)
            extra_o = obs[rng.integers(len(obs),size=args.extra)].copy()
            extra_o[:, 8] = extra_p[:, 13]
            obs, p, a = (np.concatenate([v,w]) for v,w in zip(data,(extra_o,extra_p,extra_a)))
            starts = np.append(starts,sum(sizes))
            sizes.append(args.extra)
        obs, p, a = map(tensor,(obs,p,a))
        assert p.shape[1]==PRIV
    del data
    if args.neutral:
        # Equilibrium: both observations show centered straight motion and an empty queue.
        straight = np.zeros((32,OBS), np.float32)
        straight[:,6] = np.repeat([25./36.,1.],16)
        ideal = np.zeros((32,PRIV), np.float32)
        ideal[:,6] = straight[:,6]
        ideal[:,-1] = np.tile(np.arange(16)/15.,2)
        straight, ideal = tensor(straight), tensor(ideal)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.updates, eta_min=args.lr*.03)
    # Left/right reflection leaves speed and time invariant.
    mirror_o = -torch.ones(OBS, device=args.device)
    mirror_o[6] = 1.
    mirror_p = -torch.ones(PRIV, device=args.device)
    mirror_p[6] = mirror_p[-1] = 1.
    if student:
        # Always relabel both sides with this frozen teacher. Privileged tensors
        # are used here only; they are never arguments to the student model.
        with torch.no_grad():
            def labels(current, priv):
                mean, z = teacher(current, priv)
                return DELTA_LIMIT*mean.tanh(), z
            a, z = labels(h[:, -1], student_priv)
            mirror_a, mirror_z = labels(h[:, -1]*mirror_o, student_priv*mirror_p)
            scale = torch.cat([z, mirror_z]).std(dim=0).clamp_min(.1)
            del student_priv
    status(out,'fitting',kind=args.kind, sources=sizes, updates=args.updates)
    losses = []
    with (out/'updates.jsonl').open('x') as log:
        for step in range(1,args.updates+1):
            # Give new recovery examples a chance even if earlier datasets are much larger.
            chosen = rng.integers(len(sizes), size=args.batch//2)
            j = tensor(rng.integers(starts[chosen], starts[chosen]+np.asarray(sizes)[chosen]))
            if student:
                seq = h[j]
                x = torch.cat([seq,seq*mirror_o])
                target_z = torch.cat([z[j],mirror_z[j]])
                mean, encoding = model(x)
                latent = history_encoder_loss(encoding, target_z, scale)
            else:
                mean, _ = model(torch.cat([obs[j],obs[j]*mirror_o]), torch.cat([p[j],p[j]*mirror_p]))
                latent = mean.new_zeros(())
            label = torch.cat([a[j],mirror_a[j] if student else -a[j]])
            action = F.mse_loss(mean.tanh(), label/DELTA_LIMIT)
            loss = action+args.latent_weight*latent
            if args.neutral:
                if student:
                    zero_mean, _ = model(straight.unsqueeze(1).expand(-1,WINDOW,-1))
                else:
                    zero_mean, _ = model(straight, ideal)
                loss = loss+args.neutral*zero_mean.tanh().square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            losses.append(torch.stack((action,latent)).detach())
            if step%500==0 or step==args.updates:
                mse, aux = torch.stack(losses).mean(0).tolist()
                losses.clear()
                metrics = dict(step=step, action_rmse_deg=DELTA_LIMIT*math.sqrt(mse),
                               latent_loss=aux, lr=opt.param_groups[0]['lr'])
                log.write(json.dumps(metrics)+'\n')
                log.flush()
                status(out,'fitting',**metrics)
                if step%2000==0 or step==args.updates:
                    name = 'final_model.pt' if step==args.updates else f'model_{step}.pt'
                    save(out/name,model,args.kind,updates=step,teacher_sha256=teacher_hash,seed=args.seed)
    status(out,'complete',**metrics,checkpoint_sha256=digest(out/'final_model.pt'),sources=sizes)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind',choices=('teacher','student'))
    parser.add_argument('--datasets',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--teacher',type=Path)
    parser.add_argument('--init',type=Path)
    parser.add_argument('--extra',type=int,default=0)
    parser.add_argument('--lr',type=float,default=.001)
    parser.add_argument('--batch',type=int,default=512)
    parser.add_argument('--latent-weight',type=float,default=.1)
    parser.add_argument('--neutral',type=float,default=0.)
    parser.add_argument('--updates',type=int,required=True)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--seed',type=int,default=7)
    args = parser.parse_args()
    if (args.kind=='student') != bool(args.teacher) or (args.kind=='student' and args.extra):
        parser.error('Student requires a frozen teacher and real histories')
    if args.batch<2 or args.batch%2 or args.updates<1 or args.extra<0:
        parser.error('Invalid batch or budget')
    fit(args)
