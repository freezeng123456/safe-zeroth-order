"""One responsive query for uniformly safe local progress. See unknown.md.

Supply read(x) with the initial report at zero already normalized to 0.
Bounds assume exact arithmetic, a fixed objective and ideal private randomness.
The seed argument is for replay. Do not expose it or future directions.
"""
from typing import NamedTuple
import numpy as np

class Result(NamedTuple):
    x: np.ndarray
    calls: int
    guaranteed: float
    mode: str
    level: int
    radius: float
    active: int
    trial: float
    output: float

def radius(d,c,j):
    if not c:return 1.e-6
    return min(.5,np.sqrt(c/2))*np.exp2(-.5*j)

def shrink(y,h,delta):
    """Firm threshold. The last array dimension enumerates pilot values."""
    z=(y.mean(axis=-1,keepdims=True)-y)/h
    return np.sign(z)*np.minimum(abs(z),2*np.maximum(0.,abs(z)-3*delta/h))

def interval(r,y,delta):
    """For f(r v)-f(0) <= y+2δ use the best elementary secant guarantee."""
    r=np.asarray(r)
    C=-y-2*delta
    x=np.where(r>0,r,1.)
    z=x*x
    a=np.clip(.5+C/z,0.,1.)
    b=np.minimum(1/x,np.maximum(1.,.5+.25*C/z))
    inner=a*(C+.5*(1-a)*z)
    outer=b*(C-2*(b-1)*z)
    t=np.where(inner>=outer,a,b)
    return np.where(r>0,t*r,0.),np.where(r>0,np.maximum(inner,outer),0.)

def pair(rng,delta):
    # With probability 1/2 the pair is antipodal at the high-noise radius.
    # Otherwise sample the sharp two-reading detector at one of two spacings.
    h=np.sqrt(2*delta/3)
    j=rng.integers(4)
    a,b=((2,2) if j<2 else (1,j))
    return min(1.,a*h),min(1.,b*h)

def paired_move(a,b,ym,yp,delta):
    """Sites −a v and b v. Both orientations yield a directional lower bound."""
    p=(ym-yp-2*delta-2*a*a+.5*b*b)/(a+b)
    n=(yp-ym-2*delta-2*b*b+.5*a*a)/(a+b)
    m=np.maximum(0.,p)-np.maximum(0.,n)
    return m/4,m*m/8

def solve(read,d,c,*,seed=None):
    """Exactly floor(d/2) paid calls for integer d>=12. All trials in the ball."""
    if not isinstance(d,int) or d<12 or not np.isfinite(c) or c<0:raise ValueError('check d and c')
    rng=np.random.default_rng(seed)
    k=d//2
    delta=c/np.sqrt(d)
    if c:
        j=0 if rng.random()<.8 else int(rng.geometric(.5))
        # Cap the geometric tail far below the smallest level needed in the proof.
        j=min(j,16+2*d.bit_length())
        m=k-3
    else:
        j=0
        m=k-1
    h=radius(d,c,j)
    V,R=np.linalg.qr(rng.standard_normal((d,m)),mode='reduced')
    V*=np.where(np.diag(R)<0.,-1.,1.)
    y=np.array([read(h*v) for v in V.T],dtype=float)
    if y.shape!=(m,) or not np.isfinite(y).all():raise ValueError('bad pilot report')
    w=shrink(y,h,delta)
    # Prevent a nearly constant exact pilot from turning frame roundoff
    # into an extremely short but spurious extrapolation from a stationary start.
    if not c and np.ptp(y)<=64*np.finfo(float).eps*(h*h+np.max(abs(y))):
        w.fill(0.)
    norm=np.linalg.norm(w)
    v=V@(w/norm) if norm else V[:,0]
    r=min(1.,norm/4)
    pair_gain=0.
    if c:
        a,b=pair(rng,delta)
        p=rng.normal(size=d);p/=np.linalg.norm(p)
        ym,yp=float(read(-a*p)),float(read(b*p))
        if not np.isfinite([ym,yp]).all():raise ValueError('bad pair')
        length,pair_gain=paired_move(a,b,ym,yp,delta)
    # This is the only query determined by earlier values.
    yr=float(read(r*v)) if r else float(read(.5*v))
    if not np.isfinite(yr):raise ValueError('bad trial report')
    t,gain=interval(r,yr,delta)
    # Floating safeguard only. Compare each bound to the magnitude of
    # the terms from which it was formed before choosing a candidate.
    unit=64*np.finfo(float).eps
    if gain<=unit*max(delta,r*r,float(t*t),abs(yr)):gain=0.
    if c and pair_gain<=unit*max(delta,a*a,b*b,abs(ym),abs(yp)):pair_gain=0.
    if pair_gain>gain:
        x=length*p;gain=pair_gain;mode='pair'
    elif gain>0:
        x=t*v;mode='secant'
    else:
        x=np.zeros(d);mode='hold'
    return Result(x,k,float(gain),mode,j,float(h),int(np.count_nonzero(w)),float(r),float(np.linalg.norm(x)))
