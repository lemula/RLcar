"""Evaluate three 98 kg AGX controllers on the four YAML tracks."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import fields, replace
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np
import yaml


def read_route(file, loader, cfg):
    data = yaml.safe_load(file.read_bytes())
    waypoints = data['waypoints']
    path = loader(scene_id=2, path_file=str(file), speed=cfg.target_speed,
                  wheelbase=cfg.wheelbase, delta_max=math.radians(cfg.steer_limit_deg))
    x0, y0, yaw0 = (float(path[k][0]) for k in ('x', 'y', 'yaw'))
    dx, dy = path['x'] - x0, path['y'] - y0
    c, s = math.cos(yaw0), math.sin(yaw0)
    if all('s' in pt for pt in waypoints):
        station = np.asarray([pt['s'] for pt in waypoints], dtype=float)
        if not np.isfinite(station).all() or station[0] != 0 or not np.all(np.diff(station) > 0):
            raise ValueError(f'Invalid waypoint station values in {file}')
        path['s'] = station
    if all('curvature' in pt for pt in waypoints):
        path['curvature'] = np.asarray([pt['curvature'] for pt in waypoints], dtype=float)
        if not np.isfinite(path['curvature']).all():
            raise ValueError(f'Invalid waypoint curvature in {file}')
    path.update(x=c*dx+s*dy, y=-s*dx+c*dy,
                yaw=(path['yaw']-yaw0+np.pi) % (2*np.pi)-np.pi,
                closed=bool(data.get('closed', False)), search_ahead_m=2.0)
    metadata = dict(file=str(file), sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                    frame_id=data['frame_id'], start_x_m=x0, start_y_m=y0, start_yaw_rad=yaw0,
                    length_m=float(path['s'][-1]), closed=path['closed'], samples=len(waypoints),
                    nominal_speed_mps=data.get('nominal_speed_mps'))
    return path, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=6890)
    parser.add_argument('--workers', type=int, default=4)
    options = parser.parse_args()
    project = options.project.resolve()
    output = options.output.resolve()
    config_file = project/'Training/tcm_eth_v2_200k.json'
    sys.argv = [sys.argv[0], 'evaluate', '--eth-v2', '--config', str(config_file),
                '--output', str(output), '--device', 'cpu', '--port', str(options.port)]
    sys.path.insert(0, str(project/'Training'))
    import run_tracking as tracking
    import agx_residual_environment as residual_env

    tracking.torch.set_num_threads(1)
    tracking.args.player = (project/'Build98kg/TruckTracking.x86_64').resolve(strict=True)
    source = json.loads(config_file.read_text())
    cfg = tracking.GazeboEnvConfig(**source['gazebo_env'])
    sac = tracking.SacConfig(**{field.name: source['sac'][field.name]
                                for field in fields(tracking.SacConfig) if field.name in source['sac']})
    paths_dir = project/'Assets/control/test_paths'
    files = tuple(paths_dir/name for name in ('1lane.yaml', '2u.yaml', '38.yaml', '4s.yaml'))
    loader = residual_env.generate_trajectory
    paths, routes = {}, {}
    for file in files:
        paths[str(file)], routes[file.stem] = read_route(file, loader, cfg)

    def aligned_test_trajectory(*args, **kwargs):
        file = kwargs.get('path_file')
        return paths[file] if file in paths else loader(*args, **kwargs)

    residual_env.generate_trajectory = aligned_test_trajectory
    output.mkdir(parents=True, exist_ok=False)
    models = {'tcm_40k': project/'Results/nn_model/tcm_40k_agx98kg_eth_v2_pid_teacher10k_4env/final_model.pt',
              'tcm_200k': project/'Results/nn_model/tcm_200k_agx98kg_eth_v2_pid_teacher40k_4env/final_model.pt'}
    actors = {'pid': None}
    actors.update({name:tracking.load_actor(model, sac, 'cpu', tracking.observation_size(cfg),
                                           tracking.action_limit(cfg)) for name, model in models.items()})
    steering = dict.fromkeys(actors, tracking.SteeringBase())
    delays = tuple(map(tuple, cfg.delay_choices))
    domains = {'nominal': None, 'heldout_64021': 64021, 'heldout_64022': 64022}
    cases = tuple(itertools.product(domains, routes, delays))
    base = replace(cfg, scene_id=2, scene_id_choices=(2,), sim_time=90., max_steps=1800,
                   balanced_conditions=False, balanced_nominal_recovery=False, guided_training=False,
                   initial_lateral_offsets_m=(0.,), pid_gain_choices=((35., 1.2, .7),))
    tracking.write_json(output/'evaluation_manifest.json', {
        'model_paths': {k:str(v) for k,v in models.items()},
        'checkpoint_sha256': {k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in models.items()},
        'unity_player': str(tracking.args.player), 'target_speed_mps': base.target_speed,
        'sample_time_s': base.sample_time, 'sim_time_limit_s':base.sim_time, 'max_steps':base.max_steps,
        'observation_shape': [16, 14], 'reward_mode': 'eth_v2', 'routes':routes,
        'completion': 'ETH v2 station within 0.15 m of path end and tracking within ETH thresholds.',
        'alignment': 'Translate first waypoint to (0,0), rotate its yaw to zero. Preserve waypoint order.',
        'pid_projection_search_ahead_m': 2.0, 'controllers': list(actors), 'domains':domains,
        'cases':[{'domain':d,'route':r,'delay':l} for d,r,l in cases],
    })

    def evaluate_bucket(worker, bucket):
        rows = []
        for domain, route, delay in bucket:
            seed = domains[domain]
            settings = replace(base, path_file=routes[route]['file'], path_file_choices=(routes[route]['file'],),
                               delay_choices=(delay,),
                               sim_to_real=base.sim_to_real if seed is not None else {'truth_odometry':True})
            result = tracking.evaluate_case(settings, actors, steering, domain, seed, route, delay, worker, None)
            for row in result:
                row['route'] = row.pop('scene')
            rows.extend(result)
            print(json.dumps({'worker':worker,'route':route,'domain':domain,'delay':delay,'results':result}),
                  flush=True)
        return rows

    metrics = []
    with ThreadPoolExecutor(options.workers) as pool:
        jobs = [pool.submit(evaluate_bucket, i, cases[i::options.workers]) for i in range(options.workers)]
        for future in as_completed(jobs):
            metrics.extend(future.result())
    order = {(domain,route,'_'.join(map(str,delay)),method): i
             for i,(domain,route,delay,method) in enumerate((*case, key) for case in cases for key in actors)}
    metrics.sort(key=lambda item:order[item['domain'],item['route'],item['delay'],item['policy']])
    assert len(metrics) == len(cases)*len(actors)
    tracking.write_json(output/'metrics.json', metrics)
    with (output/'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)


if __name__ == '__main__':
    main()
