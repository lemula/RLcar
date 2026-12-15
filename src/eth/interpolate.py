"""Produce individual student checkpoints along a segment in weight space."""
import argparse
from copy import deepcopy
from pathlib import Path
import torch
from .cli import digest,load,save,status,write_json
from .drive import manifest


@torch.no_grad()
def interpolate(left,right,weight):
    if not 0.<=weight<=1.:
        raise ValueError('Expected interpolation weight in [0,1]')
    out=deepcopy(left)
    first,second=dict(out.named_parameters()),dict(right.named_parameters())
    if first.keys()!=second.keys():
        raise ValueError('Students do not share a parameter layout')
    for name,dst in first.items():
        if dst.shape!=second[name].shape:
            raise ValueError('Shape mismatch: '+name)
        dst.lerp_(second[name],weight)
    out.gru.flatten_parameters()
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--left',type=Path,required=True)
    p.add_argument('--right',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--percent',type=int,nargs='+',default=[25,50,75],choices=range(1,100))
    args=p.parse_args()
    torch.set_num_threads(1)
    a,b=[load(pt,'student') for pt in (args.left,args.right)]
    args.output.mkdir(parents=True,exist_ok=False)
    write_json(args.output/'manifest.json',manifest(args))
    for portion in sorted(set(args.percent)):
        model=interpolate(a,b,portion/100.)
        save(args.output/f'model_{portion}.pt',model,'student',weight=portion/100.,
             left_sha256=digest(args.left),right_sha256=digest(args.right))
    status(args.output,'complete',weights=args.percent)


if __name__=='__main__':
    main()
