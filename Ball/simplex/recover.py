"""Use existing readings from the tilted first batch if the final guard rejects."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'feedback_finite'))
from solver import solve_noise
from noise import PLANS
from certified import robust_step

def solve_recover(read,d=2048,*,seed=None,iterations=20):
    """Return (guarded solver result, fallback bracket or None), no extra calls."""
    n=PLANS[d][0][0]
    A=np.empty((d,n))
    y=np.empty(n)
    i=0
    def remember(x):
        nonlocal i
        val=read(x)
        if i<n:
            A[:,i]=x
            y[i]=val
        i+=1
        return val
    result=solve_noise(remember,d,seed=seed,guard=True)
    if not result.rejected:return result,None
    extra=robust_step(A,y,result.c_star/np.sqrt(d),iterations=iterations,radius=.99)
    return result._replace(x=extra.point),extra

def trial(d,radius,seed,noisy):
    u=np.sin(np.arange(d)+1.)
    u*=radius/np.linalg.norm(u)
    lam=np.linspace(1.,4.,d) if radius else np.full(d,4.)
    def gap(x):
        v=x-u
        return .5*(lam@(v*v)+(4-lam)@np.maximum(v,0.)**2)
    start=gap(0.)
    delta=float(PLANS[d][1])/np.sqrt(d) if noisy else 0.
    n=0
    def read(x):
        nonlocal n
        n+=1
        sign=1 if u@x>=0 else -1
        return gap(x)-start+(1+sign)*delta
    result,bracket=solve_recover(read,d,seed=seed)
    assert n==result.calls==d//2
    assert result.rejected and bracket is not None
    assert gap(result.x)-start<=bracket.change_upper+1.e-13
    if radius==0.:assert not result.x.any()
    print(d,radius,seed,n,start,gap(result.anchors[-1]),gap(result.x),bracket.change_upper,bracket.relaxed_lower,bracket.iterations,flush=True)

if __name__=='__main__':
    print('d radius seed calls start unguarded recovered certified_upper relaxed_lower iterations')
    trial(2048,0.,103,False)
    trial(2048,.006,109,True)
    trial(4096,.01,110,True)
