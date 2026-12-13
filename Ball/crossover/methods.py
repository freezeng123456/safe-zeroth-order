"""Algorithms for the blocked forecast. Callable reference for the two-reading correction."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from recursive import plan
from probe import frame

@lru_cache(None)
def setup(d,c,J):
    k=d//2
    if J==1:return [k],[.30],(1/d if c==0 else np.sqrt(2*c/3)),1.
    p=plan(d,c,J)
    return p['readings'],[b/4 for b in p['betas']],p['radius'],.99

def offset(d,delta,r):
    # From the proposed radius to a second location, both inside the ball.
    h=min(.5,np.sqrt(8*delta/3)) if delta else 1/d
    return np.where(r>=h,-h,h)

def safety(delta,r,y):
    return r*np.clip(1-(y+2*delta)/np.maximum(.5*r*r,1.e-300),0,1)

def correct(d,delta,r,y0,y1):
    a=offset(d,delta,r)
    slope=(y1-y0)/a-1.25*a
    eps=2*delta/np.abs(a)+.75*np.abs(a)
    step=np.sign(slope)*np.maximum(np.abs(slope)-eps,0.)
    trust=np.clip(r-.4*step,0.,1.)
    return np.where(y0+2*delta<=0,trust,safety(delta,r,y0))

def radial(read,d,c,rng=None):
    """Return the corrected point from exactly floor(d/2) calls. Initial y(0)=0."""
    if d<8 or not 0<=c<=.02985: raise ValueError
    if rng is None:rng=np.random.default_rng()
    b=d//2-2
    delta=c/np.sqrt(d)
    h=setup(d,c,1)[2]
    V=frame(d,b,rng)
    y=np.array([read(h*v) for v in V.T])
    z=.3*V@((y.mean()-y)/h)
    l=np.linalg.norm(z)
    v=z/l if l>0 else V[:,0]
    r=min(l,1.)
    a=offset(d,delta,r)
    y0=read(r*v)
    y1=read((r+a)*v)
    return v*correct(d,delta,r,y0,y1)
