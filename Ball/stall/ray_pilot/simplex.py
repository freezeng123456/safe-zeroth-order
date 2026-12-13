"""Private 62-vertex monotone inversion, then two certified ray readings.
See simplex.md for the restricted score class, the full safety class and limits.
"""
from typing import NamedTuple
import numpy as np

DELTA=.02/np.sqrt(128)
D=.02592
GAMMA=np.sqrt(2*D)
T=1.0001
R=1.-1.e-10
N=62
CAP=.38

class Result(NamedTuple):
    output: np.ndarray
    direction: np.ndarray
    calls: int
    safe_slope: float

def frame(rng):
    q,r=np.linalg.qr(rng.standard_normal((128,N-1)),mode="reduced")
    q*=np.where(np.diag(r)<0,-1.,1.)
    # Rows of the Helmert matrix, with zero-sum columns in the ambient frame.
    h=np.zeros((N-1,N))
    for i in range(1,N):
        h[i-1,:i]=1.
        h[i-1,i]=-i
        h[i-1]/=np.sqrt(i*(i+1))
    return np.sqrt(N/(N-1))*q@h

def psi(x):
    return -1.25*x+1.1*np.sqrt(1-x*x)

def recover(y):
    y=np.asarray(y,float)/(R*GAMMA)
    if y.shape!=(N,) or not np.isfinite(y).all():
        raise ValueError("pilot reports")
    low,high=psi(CAP),psi(-CAP)
    left,right=y.min()-high,y.max()-low
    norm2=1.25**2+1.1**2
    def inverse(alpha):
        val=np.clip(y-alpha,low,high)
        return (-1.25*val+1.1*np.sqrt(norm2-val*val))/norm2
    for _ in range(64):
        mid=(left+right)/2
        if inverse(mid).sum()<0:
            left=mid
        else:
            right=mid
    return inverse((left+right)/2)

def certified_ray(read,v):
    g=GAMMA/T
    a,b=.2,.3125
    ym,yp=float(read(-g*a*v)),float(read(g*b*v))
    if not np.isfinite([ym,yp]).all():
        raise ValueError("ray reports")
    margin=ym-yp-2*DELTA-g*g*(2*a*a-b*b/2)
    # Conservative roundoff margin. The theorem uses real arithmetic.
    tol=64*np.finfo(float).eps*(abs(ym)+abs(yp)+g*g)
    safe=max(0.,(margin-tol)/(g*(a+b)))
    return Result(min(safe/2,g/10)*v,v,64,safe)

def solve(read,*,seed=None):
    """read(x) consumes one paid call. Free y(0)=0. Keep seed private."""
    A=frame(np.random.default_rng(seed))
    y=[float(read(R*v)) for v in A.T]
    z=(N-1)/N*(A@recover(y))
    norm=np.linalg.norm(z)
    v=z/norm if norm>1.e-12 else A[:,0]
    return certified_ray(read,v)
