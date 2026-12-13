"""Robust two-batch solver for the continuum in continuum.md."""
import numpy as np
from classifier import H,A,B,C,D,R,S,DELTA,phi_a,phi_b

def action(T,stat):
    """Vectorizable scalar decision. T is the pilot length."""
    high=phi_a(S*(T+D))-H*S*D-2*DELTA+S*D/4
    low=phi_b(S*(T-D))+H*S*D+2*DELTA
    weight=np.clip((high-stat)/np.maximum(.001,high-low),0.,1.)
    return np.minimum(1.,T*(1+(C-1)*weight)/(1+3*T*T*weight))

def continuous(read,rng=None):
    """Initial supplied report is zero. Calls read exactly 64 times in R^128."""
    if rng is None:rng=np.random.default_rng()
    V,G=np.linalg.qr(rng.normal(size=(128,63)),mode='reduced')
    V*=np.where(G.diagonal()<0,-1.,1.)
    a=np.array([(.5*R*R-read(R*v))/(R*H) for v in V.T])
    T=np.linalg.norm(a)
    if T==0.:
        read(np.zeros(128))
        return np.zeros(128)
    u=V@(a/T)
    stat=read(S*u)-.5*S*S+H*S*T
    return u*action(T,stat)
