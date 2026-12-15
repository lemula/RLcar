"""Freeze a verified v2 student for offline simulation (no teacher or optimizer)."""
import argparse
from itertools import product
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch import nn

from .audit import read, require
from .cli import digest, load, write_json
from .protocol import DELAYS, DT, FEATURES, FORMAT, SCALE, PREVIEW_S, DELTA_LIMIT, STEER_LIMIT, WINDOW, OBS


class SimulationPolicy(nn.Module):
    """Input: raw, unnormalized measurement history; output: front-wheel increment in degrees."""

    def __init__(self, traced_student):
        super().__init__()
        self.model = traced_student
        self.register_buffer('scale',torch.tensor(SCALE))
        self.delta_limit = DELTA_LIMIT
        self.width = OBS
        self.frames = WINDOW

    def forward(self, measurements: torch.Tensor) -> torch.Tensor:
        if measurements.dim()!=2 or measurements.size(0)!=self.frames or measurements.size(1)!=self.width:
            raise ValueError('Expected one 16 x 14 window')
        x = measurements.float()/self.scale
        if not bool(torch.isfinite(x).all()):
            raise ValueError('Nonfinite measurement')
        mean, _ = self.model(x.unsqueeze(0))
        return self.delta_limit*torch.tanh(mean[0])


def require_full(scores):
    expected = set(product(range(1,8),(25,36),range(len(DELAYS))))
    actual = {(int(r['scene']),int(r['speed']),int(r['delay'])) for r in scores}
    require(len(scores)==len(expected) and expected==actual,'Need a complete 84-case grid')
    require(len({r['seed'] for r in scores})==1,'Use the same base seed across the matrix')
    require(all(int(r['finished'])==1 and r['reason']=='finish' for r in scores),'Not every lap finished')


def raw_windows(rows):
    frames = np.asarray([[float(row[f'input_{i}']) for i in range(OBS)] for row in rows],np.float32)
    raw = torch.from_numpy(frames*SCALE)
    padded = torch.cat((raw[:1].expand(WINDOW-1,-1),raw),dim=0)
    return padded.unfold(0,WINDOW,1).transpose(1,2)


@torch.inference_mode()
def export(folder,out,full=False,all_windows=False):
    cfg = json.loads((folder/'manifest.json').read_text())
    audit = json.loads((folder/'audit.json').read_text())
    checkpoint = Path(cfg['args']['student'])
    sha = digest(checkpoint)
    scores = read(folder/'summary.csv')
    require(sha==audit['checkpoint_sha256']==cfg['checkpoints']['student']
            and audit['finished']==audit['completed']==len(scores)>0, 'Incomplete evaluation')
    require(audit['manifest_sha256']==digest(folder/'manifest.json') and
            audit['summary_sha256']==digest(folder/'summary.csv'), 'Stale audit')
    if full:
        require_full(scores)
        require(audit['min_checked_state_columns']==OBS,'Audit all 14 columns before release')
    torch.set_num_threads(1)
    student = load(checkpoint,'student')
    traced = torch.jit.trace(student,torch.zeros((1,WINDOW,OBS)),check_trace=True)
    policy = torch.jit.script(SimulationPolicy(traced).eval())
    out.mkdir(parents=True,exist_ok=False)
    path = out/'simulation_policy.pt'
    policy.save(str(path))
    frozen = torch.jit.load(str(path),map_location='cpu').eval()
    errors = []
    for i,trial in enumerate(scores):
        rows = read(folder/f"{i:04d}_{trial['case']}.csv")
        require(len(rows)==int(trial['steps']),'Missing trace data')
        ticks = set(np.linspace(0,len(rows)-1,9,dtype=int))
        # Include extremes and the buildup/recovery, even on very long laps.
        for key in ('ey_m','sent_deg','requested_delta_deg','heading_rad'):
            peak = max(range(len(rows)),key=lambda j:abs(float(rows[j][key])))
            ticks.update(max(0,min(len(rows)-1,peak+offset)) for offset in (-15,-1,0,1,15))
        windows = raw_windows(rows)
        for t in (range(len(rows)) if all_windows else sorted(ticks)):
            delta = float(frozen(windows[t]))
            errors.append(abs(delta-float(rows[t]['requested_delta_deg'])))
    if all_windows:
        require(len(errors)==audit['steps'],'Missing controller windows in replay')
    require(np.isfinite(errors).all() and max(errors)<1.e-4,'Export does not reproduce the recorded commands')
    shutil.copyfile(checkpoint, out/'student.pt')
    require(digest(out/'student.pt')==sha,'Checkpoint copy mismatch')
    metadata = dict(format=FORMAT,student_sha256=sha,torchscript_sha256=digest(path),
                    source=str(checkpoint),evaluation=str(folder),dt_seconds=DT,
                    validation=dict(full_grid=full,finished=audit['finished'],steps=audit['steps'],
                                    audit_sha256=digest(folder/'audit.json'),
                                    base_seeds=sorted(set(int(x['seed']) for x in scores))),
                    script_input='Raw 16 x 14 float32, oldest to current. No batch dimension. Do not pre-normalize.',
                    features=FEATURES,scale=SCALE.tolist(),preview_seconds=PREVIEW_S,
                    history='Repeat first measurement on reset. Initial sent angle = 0 deg.',
                    timing='Previous sent command is local; other columns age together, including previews.',
                    output='Steering increment in deg; sum with last sent command, clamp, then apply actuator delay.',
                    delta_limit_deg=DELTA_LIMIT,steer_limit_deg=STEER_LIMIT,
                    script_checks=len(errors),all_windows=all_windows,max_difference_deg=max(errors),simulation_only=True)
    write_json(out/'interface.json',metadata)
    print('Checks:',len(errors),'maximum difference (deg):',max(errors),'checkpoint:',sha)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--require-full',action='store_true')
    p.add_argument('--all-windows',action='store_true',help='Replay every step through the saved TorchScript file')
    args=p.parse_args()
    export(args.folder,args.output,args.require_full,args.all_windows)
