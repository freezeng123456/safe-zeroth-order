"""Two batches with paired pilots. Theory and variants in window.md.
Free y(0)=0. Implementation for d>=8 and 0<=c<=.02. Use private random seed.
"""
from typing import NamedTuple
import numpy as np

class Result(NamedTuple):
    x: np.ndarray
    calls: int
    margin: float
    guaranteed: float

def probe_radius(delta):
    return np.sqrt(8*delta/3) if delta else 1.e-6

def step(ym,yp,h,delta):
    """Vectorized single-ray decision. The cap uses the actual ray readings only."""
    raw=(ym-yp)/(2*h)
    m=raw-delta/h-.75*h
    tol=64*np.finfo(float).eps*((abs(ym)+abs(yp)+2*delta)/h+h)
    m=np.where(m>tol,m,0.)
    floor=np.sqrt(6*delta)
    base=np.minimum(.5*m,.25*floor)
    bonus=np.minimum(.5*m,.25*(m+max(0.,.5*floor-h*h/12)))
    t=np.minimum(1.,np.maximum(base,bonus))
    return t,m,t*(m-2*t)

def solve(read,d=128,c=.02,*,R=.34,seed=None):
    if not isinstance(d,int) or d<8 or not 0<=c<=.02:raise ValueError
    n=(d//2-2)//2
    delta=c/np.sqrt(d)
    h=probe_radius(delta)
    if not h<=R<=1.:raise ValueError
    V,A=np.linalg.qr(np.random.default_rng(seed).standard_normal((d,n)),mode='reduced')
    V*=np.where(np.diag(A)<0,-1.,1.)
    V/=np.maximum(1.,np.linalg.norm(V,axis=0)*(1+8*np.finfo(float).eps))
    y=np.asarray([(read(-R*w),read(R*w)) for w in V.T],float)
    if y.shape!=(n,2) or not np.isfinite(y).all():raise ValueError('bad pilot report')
    Z=V@((y[:,0]-y[:,1])/(2*R))
    norm=np.linalg.norm(Z)
    v=Z/norm if norm else V[:,0]
    ym,yp=float(read(-h*v)),float(read(h*v))
    if not np.isfinite([ym,yp]).all():raise ValueError('bad final reports')
    t,m,gain=step(ym,yp,h,delta)
    return Result(t*v,2*n+2,float(m),float(gain))
