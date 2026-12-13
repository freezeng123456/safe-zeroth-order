"""Estimate a direction on a random simplex, then verify it with two values.

Exact guarantees for d=128, c=.02, gap <=.00648, curvature in [2.45,2.55].
The output is safe on the full [1,4] class. See band.md for scope.
"""
from typing import NamedTuple
import numpy as np

class Result(NamedTuple):
    x: np.ndarray
    calls: int
    margin: float
    guaranteed: float

def simplex(n):
    """n unit vertices in n-1 dimensions, stored as columns."""
    v=np.ones(n)/np.sqrt(n)
    v[-1]-=1.
    v/=np.linalg.norm(v)
    return np.sqrt(n/(n-1))*(np.eye(n)-2*np.outer(v,v))[:-1]

def direction(y,U,R=.63):
    """Rows of y contain one pilot each. Return unit directions and estimated norms."""
    z=-(U.shape[0]/U.shape[1])*(y-y.mean(axis=-1,keepdims=True))@U.T/R
    norm=np.linalg.norm(z,axis=-1)
    unit=z/np.where(norm==0.,1.,norm)[...,None]
    return np.where((norm==0.)[...,None],np.eye(U.shape[0])[0],unit),norm

def radius(delta):
    return min(1.,np.sqrt(8*delta/3)) if delta else 1.e-6

def signed(ym,yp,h,delta):
    raw=(ym-yp)/(2*h)
    m=np.maximum(0.,abs(raw)-delta/h-.75*h)
    # Conservative comparison relative to the numbers used, for roundoff.
    m=np.where(m>64*np.finfo(float).eps*((abs(ym)+abs(yp)+2*delta)/h+h),m,0.)
    t=np.minimum(1.,m/2.55)
    return np.sign(raw)*t,m,t*(m-2*t)

def solve(read,d=128,c=.02,*,seed=None):
    """read(x) returns one scalar paid report. The initial reading is already 0."""
    if not isinstance(d,int) or d<8 or c<0 or not np.isfinite(c):raise ValueError
    k=d//2;n=k-2
    rng=np.random.default_rng(seed)
    V,R=np.linalg.qr(rng.standard_normal((d,n-1)),mode='reduced')
    V*=np.where(np.diag(R)<0,-1.,1.)
    U=simplex(n)
    sites=.63*(V@U)
    y=np.array([read(p) for p in sites.T],float)
    if y.shape!=(n,) or not np.isfinite(y).all():raise ValueError('invalid pilot report')
    v,_=direction(y,U)
    z=V@v
    delta=c/np.sqrt(d)
    h=radius(delta)
    ym=float(read(-h*z))
    yp=float(read(h*z))
    if not np.isfinite([ym,yp]).all():raise ValueError('invalid confirmation')
    t,m,b=signed(ym,yp,h,delta)
    return Result(t*z,k,float(m),float(b))
