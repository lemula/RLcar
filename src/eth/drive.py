"""C-Class demonstration collection, DAgger relabeling and independent evaluation."""
import argparse
import csv
from dataclasses import asdict, replace
from itertools import product
import json
import math
from pathlib import Path

import numpy as np
import torch

from .carsim import CarSim
from .cli import LOCAL_SIMFILE, ROOT, Curriculum, csv_write, digest, load, status, write_json
from .learning import deterministic
from .mentor import advice
from .plant import carsim_backend, trajectory_generation
from .protocol import Case, DELAYS, DT, FORMAT, RewardWeights, STEER_LIMIT


def manifest(args):
    return dict(format=FORMAT, args=vars_as_strings(args), weights=asdict(RewardWeights()), dt=DT,
                sources={str(f.relative_to(ROOT)): digest(f) for f in sorted(ROOT.rglob('*.py'))},
                tracks={name: digest(ROOT/'plant'/'track_xy'/name)
                        for name in trajectory_generation.TRACK_FILES.values()},
                car=digest(ROOT/'plant'/'cclass.par'), sim=digest(LOCAL_SIMFILE),
                checkpoints={name: digest(f) for name, f in vars(args).items()
                             if isinstance(f, Path) and f.is_file()})


def vars_as_strings(args):
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}


def summary(case, env, rows):
    errors = np.array([row['ey_m'] for row in rows])
    angle = np.array([row['sent_deg'] for row in rows])
    rate = np.array([row['sent_delta_deg'] for row in rows])
    speed = np.array([row['speed_kmh'] for row in rows])
    final = rows[-1]
    return dict(case=case.key, scene=case.scene, speed=case.speed_kmh, delay=DELAYS.index(case.bounds),
                seed=case.seeds[0], offset=case.offset_m, heading=case.heading_rad, start=case.start_fraction,
                steps=len(rows), distance=final['station_m'], route=env.path_length,
                finished=int(final['reason']=='finish'), reason=final['reason'],
                rmse=math.sqrt(np.mean(errors**2)), peak=float(abs(errors).max()),
                p95=float(np.percentile(abs(errors), 95)), mean_speed=float(speed.mean()),
                peak_steer=float(abs(angle).max()), rms_increment=math.sqrt(np.mean(rate**2)),
                reward=sum(row['reward'] for row in rows))


def episode(env, case, teacher, student, args, rng):
    obs = env.reset(case)
    rows, labels = [], []
    perturb = 0.
    while True:
        if args.rollin == 'student':
            # Evaluation has no teacher, fallback, expert, state correction or blending.
            action = deterministic(student, obs)[0]
        elif args.rollin == 'teacher':
            action = deterministic(teacher, obs)[0]
        else:
            action = advice(obs[2])
        if args.collect:
            if args.label == 'teacher':
                target, z = deterministic(teacher, obs)
            else:
                target, z = advice(obs[2]), np.zeros(0, np.float32)
            labels.append((*obs, target, z))
            action = (1.-args.blend)*action+args.blend*target
            if args.noise:
                perturb = .7*perturb+args.noise*rng.normal()
                action += perturb
        if args.audit_inputs:
            measurements = obs[0][-1].copy()
        obs, _, terminal, timeout, row = env.step(action)
        if args.audit_inputs:
            # The row describes the result of this action; log its PRE-step observation.
            row.update({f'input_{i}': float(v) for i, v in enumerate(measurements)})
            row.update(beta_rad=float(env.state.beta),yaw_rate_radps=float(env.state.yaw_rate))
        rows.append(row)
        if terminal or timeout:
            break
    return rows, labels


def cases(args):
    delays = [DELAYS[i] for i in args.delays]
    if args.segments:
        generator = Curriculum(args.seed, args.scenes, args.speeds, delays)
        turns = getattr(args,'fit_turns',False)
        if turns:
            rng = np.random.default_rng(args.seed+6709)
            centers = {5:[3159.],6:[1895.,1895.,1895.,1125.,981.,3673.]}
            lengths = {(s,v): trajectory_generation.generate_trajectory(
                s,x_res=.1,speed=v/3.6,wheelbase=2.91,delta_max=math.radians(STEER_LIMIT))['s'][-1]
                for s,v in product(args.scenes,args.speeds)}
        for _ in range(args.segments):
            case = generator.next()
            if turns:
                # Only training-side fitting. No evaluation trace or timing seed is replayed.
                at = float(rng.choice(centers[case.scene]))
                start = (at-rng.uniform(47.,126.))/(lengths[case.scene,case.speed_kmh]-195.)
                case = replace(case,start_fraction=start,segment_m=195.)
            yield case
    else:
        for scene, speed, bounds, i in product(args.scenes, args.speeds, delays, range(args.repeats)):
            if i and not any(bounds):
                continue
            yield Case(scene, speed, bounds, (args.seed+13*i, args.seed+994+19*i))


def run(args):
    output = args.output
    config = manifest(args)
    config['args'].pop('resume')
    results = []
    plant = output/'plant'
    if args.resume:
        old = json.loads((output/'manifest.json').read_text())
        for field in ('format','args','car','sim','weights','tracks','checkpoints'):
            if old[field] != config[field]:
                raise ValueError('Resume mismatch: '+field)
        required = ['mentor.py','protocol.py','carsim.py']
        if args.student or args.teacher:
            required.append('learning.py')
        for field in required:
            if old['sources'][field] != config['sources'][field]:
                raise ValueError('Controller or environment changed: '+field)
        with (output/'summary.csv').open(encoding='utf-8-sig') as f:
            results = list(csv.DictReader(f))
        plant = output/f'plant_resume_{len(results)}'
        write_json(output/f'resume_{len(results)}.json',config)
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output/'manifest.json',config)
    rng = np.random.default_rng(args.seed+500)
    teacher = load(args.teacher, 'teacher') if args.teacher else None
    student = load(args.student, 'student') if args.student else None
    with CarSim(carsim_backend, trajectory_generation, LOCAL_SIMFILE, plant, RewardWeights()) as env:
        for index, case in enumerate(cases(args)):
            if index < len(results):
                recorded = results[index]
                n = int(recorded['steps'])
                if recorded['case'] != case.key or abs(float(recorded['start'])-case.start_fraction)>1e-8:
                    raise ValueError('Case order changed at '+str(index))
                if args.collect:
                    with np.load(output/f'data_{index:04d}.npz') as data:
                        if any(len(data[k]) != n for k in data.files):
                            raise ValueError('Invalid prior sample count')
                if not args.collect or args.traces:
                    with (output/f'{index:04d}_{case.key}.csv').open(encoding='utf-8-sig') as f:
                        if sum(1 for row in csv.DictReader(f)) != n:
                            raise ValueError('Invalid prior trace count')
                if args.noise:
                    rng.normal(size=n)
                continue
            rows, samples = episode(env, case, teacher, student, args, rng)
            result = summary(case, env, rows)
            results.append(result)
            if samples:
                names = ('history', 'current', 'privileged', 'target', 'latent')
                arrays = {k: np.asarray(a, np.float32) for k, a in zip(names, zip(*samples))}
                np.savez_compressed(output/f'data_{index:04d}.npz', **arrays)
            if not args.collect or args.traces:
                csv_write(output/f'{index:04d}_{case.key}.csv', rows)
            csv_write(output/'summary.csv', results)
            status(output, 'running', index=index, **result)
    status(output, 'complete', completed=len(results), finished=sum(int(x['finished']) for x in results),
           samples=sum(int(x['steps']) for x in results), max_rmse=max(float(x['rmse']) for x in results),
           max_peak=max(float(x['peak']) for x in results))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--scenes', nargs='+', type=int, choices=range(8), default=[1,2,3,4,5,6])
    p.add_argument('--speeds', nargs='+', type=int, choices=(25,36), default=[25,36])
    p.add_argument('--delays', nargs='+', type=int, choices=range(6), default=list(range(6)))
    p.add_argument('--rollin', choices=('mentor','teacher','student'), required=True)
    p.add_argument('--teacher', type=Path)
    p.add_argument('--student', type=Path)
    p.add_argument('--audit-inputs', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--collect', action='store_true')
    p.add_argument('--traces', action='store_true')
    p.add_argument('--label', choices=('teacher','mentor'), default='mentor')
    p.add_argument('--blend', type=float, default=0.)
    p.add_argument('--noise', type=float, default=0.)
    p.add_argument('--seed', type=int, default=1009)
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--segments', type=int, default=0)
    p.add_argument('--fit-turns',action='store_true',help='Collect high-steering training windows around bends')
    args = p.parse_args()
    if args.fit_turns and not (args.collect and args.segments>0 and set(args.scenes)<={5,6}):
        p.error('--fit-turns requires collection of segments from routes 5 and/or 6')
    if args.audit_inputs and (args.collect or args.rollin!='student'):
        p.error('Audit only independent student evaluation')
    if not args.collect and (args.blend or args.noise or args.segments):
        p.error('Independent evaluation only supports full unassisted routes')
    if args.collect and 7 in args.scenes:
        p.error('Track 7 is held out')
    if bool(args.teacher) != (args.rollin=='teacher' or (args.collect and args.label=='teacher')):
        p.error('Pass a teacher only for teacher driving or relabeling')
    if bool(args.student) != (args.rollin=='student'):
        p.error('Pass student for student driving only')
    if args.segments<0 or args.repeats<1 or not 0 <= args.blend <= 1 or args.noise < 0:
        p.error('Invalid collection parameters')
    torch.set_num_threads(1)
    run(args)


if __name__ == '__main__':
    main()
