"""Causal recurrent steering policy. No reference IDs, clocks from the vehicle or true delays."""
import math
import torch
from torch import nn
import numpy as np

LIMIT=math.degrees(.4)
DT=.05
HIDDEN=48
HISTORY=(1,4,8,12,16,21,26,31)
PREVIEW=np.arange(25)*.2
SIGNED=4+len(PREVIEW)+len(HISTORY)

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp=nn.Linear(SIGNED+4,3*HIDDEN)
        self.rec=nn.Linear(HIDDEN,3*HIDDEN,bias=False)
        self.out=nn.Linear(HIDDEN,1,bias=False)
        self.direct=nn.Linear(SIGNED,1,bias=False)
        nn.init.orthogonal_(self.rec.weight)
        with torch.no_grad():
            self.inp.bias[:HIDDEN].fill_(1.)
            self.out.weight.mul_(.18)
            self.direct.weight.zero_()
            # Start with mild lateral/heading feedback and a broad curvature feedforward.
            self.direct.weight[0,0]=-.34
            self.direct.weight[0,1]=-.62
            self.direct.weight[0,5:14]=.1

    def forward(self,x,h):
        # Enforce left/right symmetry even during the first training updates.
        odd=x[:,:37]
        both=torch.cat([x,torch.cat([-odd,x[:,37:]],1)],0)
        i,j,k=self.inp(both).chunk(3,dim=1)
        a,b,c=self.rec(h).chunk(3,dim=1)
        z=torch.sigmoid(i+a)
        h=torch.lerp(torch.tanh(k+torch.sigmoid(j+b)*c),h,z)
        left,right=self.out(h).chunk(2,dim=0)
        target=self.direct(odd)+left-right
        return target[:,0],h

def features(y,heading,rate,wheel,speed,curve,v,tick,standing,sent):
    # Only the received packet is used to construct these observables.
    frame=[y/.20,heading/.22,rate/(.6*v),wheel/LIMIT]
    stand=min(20,standing+int(speed<.02))
    x=np.array([*frame,*(curve/.60),*(sent[-i]/LIMIT for i in HISTORY),
                (v-.6)/.15,speed/v-1,min(tick/30.,1.),stand/20.],np.float32)
    return x.clip(-4,4),stand

class Controller:
    def __init__(self,policy,ref,v):
        self.policy=policy
        self.ref=ref
        self.v=v
        self.h=torch.zeros(2,HIDDEN)
        self.sent=[0.]*max(HISTORY)
        self.tick=self.standing=0

    @torch.inference_mode()
    def act(self,packet):
        station,y,heading,rate,wheel,speed=packet
        curve=np.interp(station+PREVIEW*self.v,self.ref['s'],self.ref['curvature'])
        x,self.standing=features(y,heading,rate,wheel,speed,curve,self.v,self.tick,self.standing,self.sent)
        target,self.h=self.policy(torch.from_numpy(x[None]),self.h)
        du=max(-5.,min(5.,target.item()*LIMIT-self.sent[-1]))
        self.sent.append(max(-LIMIT,min(LIMIT,self.sent[-1]+du)))
        self.tick+=1
        return du,x

