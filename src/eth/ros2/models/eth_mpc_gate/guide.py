"""Optional geometric reference governor. Only the planned route and target speed are used."""
import numpy as np
from policy import Controller

def design(ref,v):
    # d is a signed normal displacement along the original alignment.
    length=ref['s'][-1]
    n=max(10,int(np.ceil(length/.14))+1)
    if n>600:
        raise ValueError('Use short planning windows for long courses')
    s=np.linspace(0.,length,n)
    h=s[1]
    k=np.interp(s,ref['s'],ref['curvature'])
    mid=.5*(k[1:]+k[:-1])
    cap=.58 if v>.6 else .59
    slope=.78/v
    def geom(d):
        dx=1-mid*(d[...,1:]+d[...,:-1])*.5
        dy=np.diff(d,axis=-1)/h
        q=np.hypot(dx,dy)
        phi=np.arctan2(dy,dx)
        curv=(k[1:-1]+np.diff(phi,axis=-1)/h)/(.5*(q[...,1:]+q[...,:-1]))
        return q,phi,curv
    def hinge(x):
        return .5*(x+np.sqrt(x*x+.00006))
    def residual(d):
        q,phi,curv=geom(d)
        dk=np.diff(curv,axis=-1)/h/q[...,1:-1]
        return np.concatenate([d,.32*phi,6*phi[...,:1],.04*(curv-k[1:-1]),.044*dk,
                        13*hinge(np.abs(curv)-cap),.45*hinge(np.abs(dk)-slope)],axis=-1)
    d=np.zeros(n)
    basis=np.eye(n)[1:]*1e-6
    for _ in range(40):
        residuals=residual(d)
        cost=residuals@residuals
        J=(residual(d+basis)-residuals)/1e-6
        direction=np.linalg.solve(J@J.T+np.eye(n-1)*.025,-J@residuals)
        if np.max(abs(direction))<1e-5:
            break
        trials=d+np.power(.5,np.arange(13))[:,None]*np.r_[0.,direction]
        scores=np.square(residual(trials)).sum(1)
        j=np.argmin(scores)
        if scores[j]>=cost: break
        d=trials[j]
    q,phi,curv=geom(d)
    length_new=np.r_[0.,np.cumsum(q*h)]
    return s,d,np.interp(s,s[1:]-h/2,phi),length_new,dict(s=length_new,curvature=np.pad(curv,1,mode='edge'))

class Guided:
    def __init__(self,policy,ref,v):
        self.s,self.d,self.phi,self.progress,plan=design(ref,v)
        self.controller=Controller(policy,plan,v)

    def act(self,packet):
        u,y,heading,rate,wheel,speed=packet
        angle=np.interp(u,self.s,self.phi)
        delta=y-np.interp(u,self.s,self.d)
        station=np.interp(u,self.s,self.progress)+delta*np.sin(angle)
        return self.controller.act((station,delta*np.cos(angle),heading-angle,rate,wheel,speed))

