"""One late calibration on a direction. The free report at the origin is zero."""
import numpy as np
from typing import NamedTuple

def tilt(n,noisy):
    if not noisy:return 1.,1.
    p=max(.1,1/n)
    return np.sqrt(n*(1-p)/(n-1)),np.sqrt(n*p)

def frame_op(V,ab):
    a,b=ab
    return a*V+(b-a)*np.mean(V,axis=-1,keepdims=True)

def pilot(y,h,delta):
    """Return the direction in untilted coordinates and the slope estimate and error."""
    n=y.shape[-1]
    a,b=tilt(n,delta>0)
    Z=frame_op((1.25*h*h-y)/h,(1/a,1/b))
    G=np.linalg.norm(Z,axis=-1)
    v=Z/np.where(G==0.,1.,G)[...,None]
    v=np.where((G==0.)[...,None],np.eye(1,n)[0],v)
    w=frame_op(v,(1/a,1/b))
    E=(.75*h+delta/h)*np.sum(abs(w),axis=-1)+delta/h*abs(w.sum(axis=-1))
    return v,G,E

def safe_radius(r,y,G,E,delta):
    """Exact safe interval endpoint on the nonnegative ray given the scalar intervals."""
    r=np.asarray(r,dtype=float)
    h=np.where(r>0.,r,1.)
    U=y+2*delta
    lower=np.maximum(np.maximum(-4.,G-E),.5*h-U/h)
    upper=np.minimum(np.minimum(4.,G+E),2*h-(y-2*delta)/h)
    b=h-np.sqrt(np.clip((2*h*h-h*lower-U)/1.5,0.,h*h))
    inner=np.where(lower<=2*b,np.maximum(0.,lower/2),
                   lower-3*b+np.sqrt((lower-3*b)**2+3*b**2))
    g=np.clip(2*h-U/h,lower,upper)
    u=np.minimum(U,-g*h+2*h*h)
    slope=-g+h+np.sqrt(np.maximum(0.,6*(u+g*h-.5*h*h)))
    outer=h+(-slope+np.sqrt(np.maximum(0.,slope*slope-8*u)))/4
    sr=np.where(u<=0.,outer,np.minimum(h,inner))
    return np.where((r>0.)&(lower<=upper+1.e-9),np.clip(sr,0.,1.),0.)

def calibrate(r,y,G,E,delta):
    h=np.where(r>0.,r,1.)
    K=np.clip(2*(y+G*h)/(h*h),1.,4.)
    wish=np.minimum(1.,G/K)
    cap=safe_radius(r,y,G,E,delta)
    # If the safety bound actually binds, retain a one-percent step margin.
    return np.where(wish<=cap,wish,.99*cap),wish,cap

class Result(NamedTuple):
    x: np.ndarray
    calls: int
    trial: float
    wish: float
    cap: float

def solve(read,d,c=0.,*,seed=None):
    """64 calls at d=128. Curvature in [1,4]. Use fresh private seed for a new solve."""
    if not isinstance(d,int) or d<6 or not np.isfinite(c) or c<0:raise ValueError
    k=d//2
    m=k-1
    h=.1 if c else 1.e-6
    delta=c/np.sqrt(d)
    R=np.random.default_rng(seed)
    V,B=np.linalg.qr(R.normal(size=(d,m)),mode='reduced')
    V*=np.where(np.diag(B)<0,-1.,1.)
    A=frame_op(V,tilt(m,c>0))
    y=np.array([read(x) for x in h*A.T],dtype=float)
    if not np.isfinite(y).all() or y.shape!=(m,):raise ValueError('invalid report')
    v,G,E=pilot(y,h,delta)
    r=min(1.,.5*G)
    p=V@v
    value=float(read(r*p))
    if not np.isfinite(value): raise ValueError('invalid report')
    t,goal,cap=calibrate(r,value,G,E,delta)
    return Result(t*p,k,float(r),float(goal),float(cap))
