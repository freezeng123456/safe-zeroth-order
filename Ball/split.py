"""Half-budget methods for the general smooth class. Uses NumPy only."""
import numpy as np
from math import sqrt
from probe import frame

def clip_to(x,r):
    n=np.linalg.norm(x)
    if n<=r:return x
    return (r/n)*x

def estimate(read,base,Q,h):
    values=np.array([read(base+h*v) for v in Q.T],dtype=float)
    return Q@((values.mean()-values)/(4*h))

def fixed(read,d,c,rng=None,k=None):
    """Asymptotically optimal private batch for vanishing noise."""
    k=d//2 if k is None else k
    if not 2<=k<=d or c<0:raise ValueError
    rng=np.random.default_rng() if rng is None else rng
    s=k/d
    theta=3*s/(4+sqrt(16-12*s+9*s*s))
    h=min(1.,sqrt(2*c/3)) if c else 1/d
    Q=frame(d,k,rng)
    G=estimate(read,np.zeros(d),Q,h)
    return clip_to((1+theta)*G,1.)

def complement(Q,k,rng):
    """Haar frame inside the orthogonal complement of the centered span."""
    Z=rng.standard_normal((Q.shape[0],k))
    for _ in range(2):
        coef=Q.T@Z
        Z-=Q@(coef-coef.mean(axis=0))
    V,R=np.linalg.qr(Z,mode='reduced')
    return V*np.where(R.diagonal()<0,-1.,1.)

def feedback(read,d,c,rng=None):
    """Two stages. d/80 second-stage readings asymptotically, at least two."""
    k=d//2
    if k<4 or c<0:raise ValueError('requires d >= 8 and c >= 0')
    rng=np.random.default_rng() if rng is None else rng
    m=max(2,(d+40)//80)
    h=min(.5,sqrt(2*c/3)) if c else 1/d
    Q=frame(d,k-m,rng)
    y=clip_to(1.2005*estimate(read,np.zeros(d),Q,h),.86)
    V=complement(Q,m,rng)
    fresh=estimate(read,y,V,h)
    return y+clip_to(fresh,sqrt(max(0.,1-y@y)))
