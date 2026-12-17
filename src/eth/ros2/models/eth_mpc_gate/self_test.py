"""Check the exported controller against synthetic observations on CPU."""
from pathlib import Path
import hashlib,sys,math
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
sys.dont_write_bytecode=True
def check():
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        expected,name=line.split('  ',1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('File checksum mismatch: '+name)
    import numpy as np
    import torch
    from hybrid import Driver
    torch.set_num_threads(1)
    model=torch.jit.load(str(ROOT/'network.ts'),map_location='cpu').eval()
    s=np.linspace(0.,8.,401)
    ref=dict(s=s,curvature=.38*np.sin(s*1.7))
    for v in (.45,.75):
        ctrl=Driver(model,ref,v)
        last=0.
        for i in range(160):
            packet=(i*.05*v,.01*math.sin(i/10),.02*math.sin(i/12),.08*math.cos(i/8),last*.8,v*min(i/12,1.))
            du,info=ctrl.act(packet)
            a,angle=info['alpha'],info['fused_deg']
            blend=a*info['mpc_deg']+(1-a)*info['eth_deg']
            if not (0<=a<=1 and abs(angle)<=math.degrees(.4)+1e-6 and abs(du)<=5.00001
                    and abs(last+du-angle)<1e-5 and abs(angle-blend)<1e-4):
                raise ValueError((v,i,info))
            last=angle
        print(f'PASS {v} m/s, 160 frames')
if __name__=='__main__':
    check()
