"""First-move constrained linear MPC and a causal recurrent student gate."""
import numpy as np
import torch
from torch import nn
from policy import Policy, LIMIT, DT, HISTORY, PREVIEW, features
from guide import design

def first_move(v,coef,N=48):
    """Eliminate future moves in a finite horizon quadratic program.
    Basis: 41 normalized measurements/preview, followed by N free commands.
    Only the move sent this cycle is box and slew constrained.
    """
    I=np.eye(41+N)
    y,p,k,w=.20*I[0],.22*I[1],.60*I[2],I[3]
    prev=I[29]
    beta=0.
    (a,e),(b,f),(c,g),(d,l)=coef
    cost=[]
    for t,u in enumerate(I[41:]):
        z=(t+.5)*DT/.2
        j=int(z)
        road=.6*((1-z+j)*I[4+j]+(z-j)*I[5+j])
        # First-order steering and identified local curvature/slip dynamics.
        nw=w+.52*(u-w)
        nk=a*k+(b+.65*d)*w+c*(nw-w)
        nb=e*k+(f+.65*l)*w+g*(nw-w)
        dp=v*DT*(.5*(k+nk)-road)
        y=y+v*DT*(p+.5*dp+.5*(beta+nb))
        p=p+dp
        cost.extend((y/.045,p/.135,(u-prev)/.40,u/6.))
        prev,k,w,beta=u,nk,nw,nb
    Q=np.stack(cost)
    B=Q[:,41:]
    gain=-np.linalg.solve(B.T@B,B.T@Q[:,:41])[0]
    return gain

class Fusion(nn.Module):
    def __init__(self,models):
        super().__init__()
        self.eth=Policy()
        self.anchor=Policy()
        self.register_buffer("threshold",torch.tensor(.12))
        self.register_buffer('mpc',torch.tensor(np.stack([first_move(m['v'],m['coef']) for m in models]),dtype=torch.float32))
        self.bias_preview=nn.Linear(13,1,bias=False)
        nn.init.zeros_(self.bias_preview.weight)
        self.encoder=nn.GRUCell(66,24)
        self.gate=nn.Sequential(nn.Linear(24,32),nn.LeakyReLU(.1),nn.Linear(32,1))
        nn.init.constant_(self.gate[-1].bias,-1.1)
        self.step_limit=float(5./LIMIT)

    def bound(self,raw,prev):
        d=self.step_limit
        u=(prev+(raw-prev).clamp(-d,d)).clamp(-1.,1.)
        if self.training:
            return u+.055*((raw-raw.detach())-(u-u.detach()))
        return u

    def forward(self,x,h,z):
        base=x[:,:41]
        bias=x[:,41:]
        new_h,old_h=h.chunk(2,dim=1)
        raw,new_h=self.eth(base,new_h)
        old,old_h=self.anchor(base,old_h)
        h=torch.cat([new_h,old_h],1)
        raw=raw+self.bias_preview(bias)[:,0]
        prev=x[:,29]
        eth=self.bound(raw,prev)
        both=torch.nn.functional.linear(base,self.mpc)
        mpc=self.bound(torch.where(x[:,37]>0,both[:,1],both[:,0]),prev)
        # Reflection-invariant evidence, including disagreement and steering response.
        # Preserve relative signs, including whether a candidate counteracts error.
        gap=mpc-eth
        obs=torch.cat([base[:,:37].abs(),base[:,37:],bias.abs(),torch.stack([
             gap*x[:,0],gap*x[:,1],gap*x[:,2],gap*x[:,3],gap*bias[:,0],gap*bias[:,4],
             x[:,4]*x[:,9],x[:,0]*x[:,4],gap.abs(),
             (prev-x[:,3]).abs(),(eth-prev).abs(),(mpc-prev).abs()],1)],1)
        z=self.encoder(obs,z)
        alpha=torch.sigmoid(self.gate(z)[:,0])
        # Bound how much the newer ETH may move the previous ETH branch
        # when the predicted MPC share is small. No delay input.
        trust=alpha.square()/(alpha.square()+self.threshold.square())
        eth=torch.lerp(self.bound(old,prev),eth,trust)
        sent=torch.lerp(eth,mpc,alpha)
        return sent,h,z,alpha,mpc,eth,raw

class Driver:
    """Reset for each route. Input is one received packet; output is degrees."""
    def __init__(self,net,ref,v,mode='mix'):
        if v not in (.45,.75) or mode not in ('mix','eth','mpc','half'):
            raise ValueError((v,mode))
        self.s,self.d,self.phi,self.progress,self.plan=design(ref,v)
        self.net,self.v,self.mode=net,v,mode
        self.h,self.z=torch.zeros(2,96),torch.zeros(1,24)
        self.tick=self.standing=0
        self.sent=[0.]*max(HISTORY)

    @torch.inference_mode()
    def act(self,packet):
        u,y,p,rate,wheel,speed=packet
        angle=np.interp(u,self.s,self.phi)
        delta=y-np.interp(u,self.s,self.d)
        station=np.interp(u,self.s,self.progress)+delta*np.sin(angle)
        curves=np.interp(station+PREVIEW*self.v,self.plan['s'],self.plan['curvature'])
        x,self.standing=features(delta*np.cos(angle),p-angle,rate,wheel,speed,curves,
                                 self.v,self.tick,self.standing,self.sent)
        deviation=np.interp(station+PREVIEW[:13]*self.v,self.progress,self.d)
        x=np.concatenate([x,np.clip(deviation/.12,-4,4).astype(np.float32)])
        out,self.h,self.z,a,m,e,_=self.net(torch.from_numpy(x[None]),self.h,self.z)
        alpha={'mix':a.item(),'mpc':1.,'eth':0.,'half':.5}[self.mode]
        mpc,eth=m.item()*LIMIT,e.item()*LIMIT
        prev=self.sent[-1]
        du=float(np.clip(alpha*mpc+(1-alpha)*eth-prev,-5.,5.))
        sent=max(-LIMIT,min(LIMIT,prev+du))
        self.sent.append(sent)
        self.tick+=1
        return sent-prev,dict(alpha=alpha,eth_update_fraction=a.item()**2/(a.item()**2+float(self.net.threshold)**2),mpc_deg=mpc,eth_deg=eth,fused_deg=sent)
