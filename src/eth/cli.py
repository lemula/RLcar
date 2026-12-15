"""Run teacher PPO, student distillation, or paired CarSim evaluation."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
import hashlib
from itertools import product
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .carsim import CarSim
from .learning import VALUE_SCALE, Student, Teacher, batched, deterministic, distill, gae, ppo_update
from .plant import carsim_backend, trajectory_generation
from .protocol import (DELAYS, DELTA_LIMIT, DT, FEATURES, FORMAT, PREVIEW_S, PRIV, PRIV_FEATURES,
                       PRIV_SCALE, SCALE, STEER_LIMIT, WINDOW,
                       Case, RewardWeights)

ROOT = Path(__file__).resolve().parent
LOCAL_SIMFILE = ROOT/'plant'/'simfile.sim'
ALL_SCENES = trajectory_generation.SUPPORTED_SCENE_IDS
DEFAULT_SCENES = {'train-teacher': ALL_SCENES[:-1], 'distill': ALL_SCENES[:-1],
                  'evaluate': ALL_SCENES, 'probe': (4,)}


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            sha.update(block)
    return sha.hexdigest()


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    for attempt in range(12):
        try:
            temp.replace(path)
            return
        except PermissionError:
            # A Windows reader may temporarily deny delete-sharing on the old status.
            if attempt == 11:
                raise
            time.sleep(.05*(attempt+1))


def status(out, stage, **values):
    message = dict(status=stage, **values)
    write_json(out/'status.json', message)
    print(json.dumps(message, allow_nan=False), flush=True)


def csv_write(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(path, model, kind, **metadata):
    temp = path.with_suffix('.tmp')
    torch.save(dict(format=FORMAT, kind=kind, state=model.state_dict(), **metadata), temp)
    temp.replace(path)


def load(path, kind, device='cpu'):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get('format') != FORMAT or checkpoint.get('kind') != kind:
        raise ValueError(f'Not an {FORMAT} {kind} checkpoint: {path}')
    model = (Teacher if kind == 'teacher' else Student)().to(device)
    model.load_state_dict(checkpoint['state'], strict=True)
    return model.eval()


# Manual promotion only: select a stage and warm-start from a verified teacher.
# Scene zero is a straight training/evaluation fixture, not one of the seven tracks.
STAGES = {
    1: ((0, 1, 2), (25,), DELAYS[:1]),
    2: ((1, 2, 3), (25, 36), DELAYS[:1]),
    3: ((1, 2, 3, 4), (25, 36), DELAYS[:3]),
    4: (ALL_SCENES[:-1], (25, 36), DELAYS[:5]),
    5: (ALL_SCENES[:-1], (25, 36), DELAYS),
}


class Curriculum:
    def __init__(self, seed, scenes, speeds, delays=DELAYS):
        self.rng = np.random.default_rng(seed)
        self.cases = list(product(scenes, speeds, delays))
        self.pending = []

    def next(self):
        if not self.pending:
            self.pending = list(self.rng.permutation(len(self.cases)))
        scene, speed, delay = self.cases[self.pending.pop()]
        seeds = tuple(map(int, self.rng.integers(10_000, 2**31, size=2)))
        offset = float(self.rng.uniform(-.8, .8)) if self.rng.random() < .35 else 0.
        heading = math.radians(self.rng.uniform(-3., 3.)) if self.rng.random() < .35 else 0.
        return Case(scene, speed, delay, seeds, start_fraction=float(self.rng.uniform()),
                    offset_m=offset, heading_rad=heading, segment_m=float(self.rng.choice((100, 200, 300))))


@torch.inference_mode()
def collect_ppo(env, model, obs, curriculum, n, history_policy=False, gae_lambda=.95):
    records, counts, reasons = [], Counter(), Counter()
    if obs is None:
        obs = env.reset(curriculum.next())
    for _ in range(n):
        case = env.case
        counts[f'{case.scene}/{case.speed_kmh}/'+','.join(map(str, case.bounds))] += 1
        inputs = (obs[0] if history_policy else obs[1], obs[2])
        current, privileged = batched(inputs)
        mean, _ = model(current, privileged)
        distribution = model.distribution(mean)
        raw = distribution.sample()
        value = model.value(current, privileged).item()
        next_obs, reward, terminal, timeout, row = env.step(DELTA_LIMIT*raw.tanh().item())
        next_inputs = (next_obs[0] if history_policy else next_obs[1], next_obs[2])
        value_next = 0. if terminal else model.value(*batched(next_inputs)).item()
        records.append((*inputs, raw.item(), distribution.log_prob(raw).item(), value, reward,
                        value_next, terminal, timeout))
        if row['reason']:
            reasons[row['reason']] += 1
        obs = env.reset(curriculum.next()) if terminal or timeout else next_obs
    columns = list(zip(*records))
    current, privileged, raw, logp, values, rewards, next_values = [np.asarray(x, np.float32) for x in columns[:7]]
    terminals, timeouts = [np.asarray(x, bool) for x in columns[7:]]
    adv, returns = gae(rewards, values, next_values, terminals, timeouts, lam=gae_lambda)
    return obs, (current, privileged, raw, logp, adv, returns), float(rewards.mean()), counts, reasons


def train(env, args):
    model = (load(args.teacher, 'teacher', args.device).train() if args.teacher
             else Teacher(args.log_std).to(args.device))
    sampler = Teacher().eval()
    opt = model.optimizer(args.lr, args.critic_lr)
    anchor_weight = getattr(args, 'anchor_kl', 0.)
    anchor = load(args.teacher, 'teacher', args.device).requires_grad_(False) if anchor_weight else None
    rng = np.random.default_rng(args.seed+101)
    curriculum = Curriculum(args.seed, args.scenes, args.speeds, args.delays)
    obs, coverage = None, Counter()
    with (args.output/'updates.jsonl').open('x', encoding='utf-8') as logs:
        for start in range(0, args.steps, args.rollout):
            sampler.load_state_dict(model.state_dict())
            n = min(args.rollout, args.steps-start)
            obs, data, reward, counts, reasons = collect_ppo(env, sampler, obs, curriculum, n)
            coverage.update(counts)
            metrics = ppo_update(model, opt, data, args.device, rng,
                                 anchor=anchor, anchor_weight=anchor_weight)
            step = start+n
            metrics.update(steps=step, curriculum_stage=args.stage, reward_mean=reward, outcomes=dict(reasons),
                           log_std=float(model.log_std.detach()))
            logs.write(json.dumps(metrics, allow_nan=False)+'\n')
            logs.flush()
            status(args.output, 'training', **metrics)
            if step == args.steps or step % (10*args.rollout) == 0:
                name = 'final_model.pt' if step == args.steps else f'checkpoint_{step}.pt'
                save(args.output/name, model, 'teacher', steps=step, seed=args.seed, stage=args.stage)
    status(args.output, 'complete', steps=args.steps, coverage=dict(coverage),
           checkpoint_sha256=digest(args.output/'final_model.pt'))


def teacher_labels(env, teacher, student, curriculum, n):
    samples = []
    while len(samples) < n:
        case = curriculum.next()
        obs = env.reset(case)
        for tick in range(n-len(samples)):
            label, latent = deterministic(teacher, obs)
            action = label if student is None else deterministic(student, obs)[0]
            samples.append((obs[0], label, latent, case.scene, case.speed_kmh, case.bounds, case.seeds, tick))
            obs, _, terminal, timeout, _ = env.step(action)
            if terminal or timeout:
                break
    names = ('history', 'teacher_delta_deg', 'teacher_latent', 'scene', 'speed_kmh', 'bounds', 'seeds', 'tick')
    return {key: np.asarray(values, np.float32 if i < 3 else np.int64)
            for i, (key, values) in enumerate(zip(names, zip(*samples)))}


def train_student(env, args):
    teacher = load(args.teacher, 'teacher')
    teacher.requires_grad_(False)
    teacher_hash = digest(args.teacher)
    model = Student().to(args.device)
    model.actor.load_state_dict(teacher.actor.state_dict())
    sampler = Student().eval()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed+101)
    curriculum = Curriculum(args.seed+20_000, args.scenes, args.speeds, args.delays)
    parts = []
    with (args.output/'updates.jsonl').open('x', encoding='utf-8') as logs:
        for round_, n in enumerate([args.bootstrap]+[args.dagger_samples]*args.dagger_rounds):
            sampler.load_state_dict(model.state_dict())
            data = teacher_labels(env, teacher, sampler if round_ else None, curriculum, n)
            np.savez_compressed(args.output/f'dataset_{round_}.npz', **data)
            keys = ('history', 'teacher_delta_deg', 'teacher_latent')
            parts.append(tuple(data[key] for key in keys))
            arrays = [np.concatenate(values) for values in zip(*parts)]
            metrics = distill(model, opt, *arrays, args.device, rng, args.latent_weight, epochs=args.epochs)
            metrics.update(round=round_, samples=len(arrays[0]), rollin='student' if round_ else 'teacher')
            logs.write(json.dumps(metrics, allow_nan=False)+'\n')
            logs.flush()
            status(args.output, 'distilling', **metrics)
            save(args.output/f'student_{round_}.pt', model, 'student', teacher_sha256=teacher_hash)
    save(args.output/'final_model.pt', model, 'student', teacher_sha256=teacher_hash)
    status(args.output, 'complete', samples=metrics['samples'], teacher_sha256=teacher_hash,
           checkpoint_sha256=digest(args.output/'final_model.pt'))


def evaluate(env, args):
    candidates = {kind: load(path, kind) for kind, path in (('teacher', args.teacher), ('student', args.student))
                  if path is not None}
    summary = []
    for scene, speed, bounds, seed_i in product(args.scenes, args.speeds, args.delays, range(args.repeats)):
        if seed_i and not any(bounds):
            continue
        case = Case(scene, speed, bounds, (1009+13*seed_i, 2003+19*seed_i))
        runs = {}
        for kind, model in candidates.items():
            obs = env.reset(case)
            trace = []
            while True:
                obs, _, terminal, timeout, row = env.step(deterministic(model, obs)[0])
                trace.append(row)
                if terminal or timeout:
                    break
            runs[kind] = trace
            folder = args.output/case.key/kind
            folder.mkdir(parents=True)
            csv_write(folder/'trace.csv', trace)
        shared = min(max(x['station_m'] for x in trace) for trace in runs.values())
        grid = np.linspace(0., shared, max(2, int(shared*4)+1))
        schedule = None
        n_common = min(map(len, runs.values()))
        for kind, trace in runs.items():
            pair = [(x['sensor_delay'], x['actuator_delay']) for x in trace[:n_common]]
            if schedule is not None and pair != schedule:
                raise RuntimeError('Paired runs did not receive the same delay sequence')
            schedule = pair
            errors = np.array([x['ey_m'] for x in trace])
            stations, indices = np.unique(np.maximum.accumulate([x['station_m'] for x in trace]), return_index=True)
            rmse_shared = float(np.sqrt(np.mean(np.interp(grid, stations, errors[indices])**2))) if shared > 0 else None
            summary.append(dict(case=case.key, policy=kind, finished=trace[-1]['reason']=='finish',
                                reason=trace[-1]['reason'], distance_m=float(stations[-1]), route_m=env.path_length,
                                shared_m=shared, shared_rmse_m=rmse_shared, time_rmse_m=float(np.sqrt(np.mean(errors**2))),
                                peak_ey_m=float(np.abs(errors).max()), reward=sum(x['reward'] for x in trace)))
        csv_write(args.output/'summary.csv', summary)
        status(args.output, 'evaluating', completed_runs=len(summary))
    status(args.output, 'complete', completed_runs=len(summary))


def probe(env, args):
    completed = 0
    ticks = 24
    for scene, speed, bounds in product(args.scenes, args.speeds, (DELAYS[0], DELAYS[4])):
        case = Case(scene, speed, bounds, (1009, 2003), seconds=2)
        status(args.output, 'probing', case=case.key, completed_cases=completed, training=False)
        env.reset(case)
        rows = []
        for tick in range(ticks):
            action = 1. if tick == 0 else -1. if tick == 14 else 0.
            obs, _, done, truncated, row = env.step(action)
            if done or truncated:
                raise RuntimeError(f'{case.key}: unexpected probe stop: {row["reason"]}')
            if obs[0].shape != (WINDOW, len(FEATURES)) or obs[1].shape != (len(FEATURES),) or obs[2].shape != (PRIV,):
                raise RuntimeError(f'{case.key}: invalid observation shape')
            rows.append(row)
        arrival = next((i for i, row in enumerate(rows) if row['applied_deg'] == 1.), None)
        if arrival is None or (arrival == 0) != (bounds == DELAYS[0]):
            raise RuntimeError(f'{case.key}: unexpected steering command arrival: {arrival}')
        if max(abs(row['wheel_feedback_deg']) for row in rows) < .1:
            raise RuntimeError(f'{case.key}: no wheel response in CarSim feedback channels')
        csv_write(args.output/f'{case.key}.csv', rows)
        completed += 1
    status(args.output, 'complete', completed_cases=completed, probe_ticks=ticks*completed, training=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('train-teacher', 'distill', 'evaluate', 'probe'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--simfile', type=Path, default=LOCAL_SIMFILE, help='Optional CarSim template data override')
    parser.add_argument('--weights', type=Path, help='JSON overrides for reward weights')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--stage', type=int, choices=STAGES, help='Manual curriculum stage (teacher default: 1)')
    parser.add_argument('--scenes', nargs='+', type=int, choices=(0, *ALL_SCENES))
    parser.add_argument('--speeds', nargs='+', type=int, choices=(25, 36))
    parser.add_argument('--teacher', type=Path)
    parser.add_argument('--student', type=Path)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--rollout', type=int, default=2048)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--critic-lr', type=float, default=3e-4)
    parser.add_argument('--anchor-kl', type=float, default=0., help='KL weight to frozen warm start for PPO')
    parser.add_argument('--log-std', type=float, help='Initial PPO log std for a fresh teacher (default -3.2)')
    parser.add_argument('--bootstrap', type=int, default=50_000)
    parser.add_argument('--dagger-samples', type=int, default=25_000)
    parser.add_argument('--dagger-rounds', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--latent-weight', type=float, default=.1)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.command == 'train-teacher' and (not args.steps or args.steps < 2 or args.rollout < 2):
        parser.error('train-teacher requires explicit --steps >= 2 and --rollout >= 2')
    if args.command == 'distill' and (not args.teacher or args.bootstrap < 1 or args.dagger_samples < 1
                                     or args.dagger_rounds < 0 or args.epochs < 1):
        parser.error('distill requires --teacher and valid sample counts')
    if args.command == 'evaluate' and (not (args.teacher or args.student) or args.repeats < 1):
        parser.error('evaluate requires --teacher and/or --student, and --repeats >= 1')
    if not (math.isfinite(args.lr) and math.isfinite(args.latent_weight) and args.lr > 0 and args.latent_weight >= 0):
        parser.error('Invalid learning rate or latent-loss weight')
    if not math.isfinite(args.anchor_kl) or args.anchor_kl < 0 or (
            args.anchor_kl and (args.command != 'train-teacher' or not args.teacher)):
        parser.error('--anchor-kl requires train-teacher and a warm-start --teacher')
    if args.command == 'train-teacher' and args.student:
        parser.error('A teacher can only warm-start from --teacher')
    if args.command == 'train-teacher' and args.stage is None:
        args.stage = 1
    if args.stage and args.command == 'probe':
        parser.error('probe uses fixed delays; omit --stage')
    if args.log_std is not None and (args.teacher or args.command != 'train-teacher' or not -4 <= args.log_std <= 0):
        parser.error('--log-std requires a fresh teacher and a value in [-4, 0]')
    if args.command == 'train-teacher' and not args.teacher:
        args.log_std = -3.2 if args.log_std is None else args.log_std
    if not math.isfinite(args.critic_lr) or args.critic_lr <= 0:
        parser.error('Invalid critic learning rate')
    scenes, speeds, args.delays = (STAGES[args.stage] if args.stage else
                                   (DEFAULT_SCENES[args.command], (25, 36), DELAYS))
    if args.command == 'probe':
        args.delays = (DELAYS[0], DELAYS[4])
    args.scenes = tuple(dict.fromkeys(args.scenes or scenes))
    args.speeds = tuple(dict.fromkeys(args.speeds or speeds))
    if args.command in ('train-teacher', 'distill') and 7 in args.scenes:
        parser.error('Scene 7 is reserved for evaluation')
    if args.stage and (not set(args.scenes) <= set(scenes) or not set(args.speeds) <= set(speeds)):
        parser.error('Scene or speed outside selected stage; adjust --stage')
    template = args.simfile.resolve(strict=True)
    args.simfile = template
    args.output = args.output.resolve()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    weights = RewardWeights(**json.loads(args.weights.read_text(encoding='utf-8'))) if args.weights else RewardWeights()
    input_path = carsim_backend.CarSimBackend._resolve_input_par_path(str(template))
    if not input_path:
        parser.error(f'Missing INPUT in CarSim template {template}')
    par = (template.parent/input_path).resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/'manifest.json', dict(format=FORMAT, args={k: str(v) if isinstance(v, Path) else v
               for k, v in vars(args).items()}, weights=asdict(weights), dt_s=DT, frames=WINDOW, features=FEATURES,
               privileged_features=PRIV_FEATURES, privileged_scale=PRIV_SCALE.tolist(),
               preview_seconds=PREVIEW_S, value_scale=VALUE_SCALE,
               scale=SCALE.tolist(), delta_limit_deg=DELTA_LIMIT, steer_limit_deg=STEER_LIMIT,
               input_par_sha256=digest(par), simfile_sha256=digest(template),
               local_sources_sha256={str(path.relative_to(ROOT)): digest(path) for path in sorted(ROOT.rglob('*.py'))},
               track_sha256={name: digest(ROOT/'plant'/'track_xy'/name)
                             for name in trajectory_generation.TRACK_FILES.values()},
               checkpoint_sha256={k: digest(v) for k, v in (('teacher', args.teacher), ('student', args.student)) if v}))
    try:
        with CarSim(carsim_backend, trajectory_generation, template, args.output/'plant', weights) as env:
            {'train-teacher': train, 'distill': train_student, 'evaluate': evaluate, 'probe': probe}[args.command](env, args)
    except Exception as exc:
        status(args.output, 'failed', error=str(exc))
        raise


if __name__ == '__main__':
    main()
