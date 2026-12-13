"""Orthogonal blocks with feedback. NumPy only. plan() needs no d by k arrays."""
from fractions import Fraction as F
from math import sqrt, exp
import numpy as np
from extrapolate_check import certified_block

def plan(d,c,blocks=None,finite_example=False):
    """Return the legal query counts, step multipliers and proved bounds."""
    if d<8 or not 0<=c<=.02985:raise ValueError('need d >= 8 and 0 <= c <= .02985')
    k=d//2
    if finite_example:
        if d!=262144 or c>1.e-8:raise ValueError('outside the finite example')
        if blocks not in (None,2):raise ValueError('finite example requires two stages')
        blocks=2
    if blocks is None:
        blocks=min(k//2,max(1,round(sqrt(.263*d/2))))
    if not isinstance(blocks,int) or not 1<=blocks<=k//2:raise ValueError('need two readings per block')
    sizes=[k//blocks+int(j<k%blocks) for j in range(blocks)]
    unused=d-k+blocks
    S=F(0)
    steps=[]
    for b in reversed(sizes):
        unused+=b-1
        S,mul,lam=certified_block(F(b-1,unused),S)
        steps.append(float(mul))
    assert unused==d and sum(sizes)==k
    if finite_example:
        cap=.96
        h=1.e-4
        bound=1.0321
    else:
        cap=.99
        cbar=c if c else d**-2
        h=sqrt(2*cbar/3)
        p=min(1.,1210/d,4*exp(-d/1260))
        H=min(sizes)/(min(sizes)-1)*d/(d-2)
        bound=min(8.,(sqrt(float(2*(1-S))+8*p)+sqrt(2*H*cbar))**2)
    return dict(readings=sizes,betas=steps[::-1],cap=cap,radius=h,
                ideal_gap=float(2*(1-S)),gap_bound=bound)

def recursive(read,d,c,*,blocks=None,rng=None,finite_example=False):
    """Use only in dimensions where a dense d by k frame is affordable.

    read(x) gives a scalar at x in the ball. The initial report was 0.
    The guarantee assumes real arithmetic and fresh private random bits.
    """
    setup=plan(d,c,blocks,finite_example)
    if rng is None:rng=np.random.default_rng()
    z=np.zeros(d)
    used=np.empty((d,d//2-len(setup['readings'])))
    n=0
    h=setup['radius']
    for b,beta in zip(setup['readings'],setup['betas']):
        G=rng.normal(size=(d,b))
        if n:
            U=used[:,:n]
            for _ in range(2):G-=U@(U.T@G)
        V,L=np.linalg.qr(G,mode='reduced')
        V*=np.where(L.diagonal()<0,-1.,1.)
        y=np.array([read(z+h*v) for v in V.T])
        z=z+beta*(V@(y.mean()-y))/(4*h)
        z=z/max(1.,np.linalg.norm(z)/setup['cap'])
        # Householder reflection maps the last axis to the mean direction.
        # The other b-1 columns span the centered measurements.
        t=np.full(b,1/sqrt(b))
        t[-1]-=1.
        t/=np.linalg.norm(t)
        used[:,n:n+b-1]=V[:,:-1]-2*np.outer(V@t,t[:-1])
        n+=b-1
    return z
