"""Stop pairing when the measured slope norm is large, then acquire a fresh block.

At d=128, c=.02, see README.md. R and L affect scored guarantees, never safety.
A zero at the origin is already supplied. Call solve with a private random seed.
"""
import numpy as np
from typing import NamedTuple

class Result(NamedTuple):
    x: np.ndarray
    calls: int
    first_pairs: int
    rank: int
    margin: float
    guaranteed: float

def constants(d,c,R,L):
    delta=c/np.sqrt(d)
    h=np.sqrt(8*delta/3) if delta else 1.e-6
    B=2*delta/h+.75*h+L*h*h/6
    b=.75*h-L*h*h/6
    E=delta/R+L*R*R/6
    return delta,h,B,b,E

def checkpoints(n):
    return sorted({max(1,round(n*j/31)) for j in (5,9,13,17,21,25)}.intersection(range(1,n-1)))

def simplex(j):
    # Ordered vertices of an orthogonally invariant centered simplex
    u=np.ones(j)/np.sqrt(j)
    u[-1]-=1
    u/=np.linalg.norm(u)
    return (np.eye(j)-2*np.outer(u,u))[:-1]*np.sqrt(j/(j-1))

def propose(y,U,R):
    v=-(y-y.mean(axis=-1,keepdims=True))@U.T/R
    z=np.linalg.norm(v,axis=-1)
    return np.where((z==0)[...,None],np.eye(1,U.shape[0])[0],
                    v/np.where(z==0.,1.,z)[...,None])

def step(ym,yp,h,delta,b):
    raw=(ym-yp)/(2*h)
    m=raw-delta/h-.75*h
    unit=64*np.finfo(float).eps
    m=np.where(m>unit*((abs(ym)+abs(yp)+2*delta)/h+h),m,0.)
    K=np.clip((ym+yp)/h**2,1.,4.)
    base=np.minimum(m,(m+b)/4)
    length=np.where(m<=b,base,np.clip(raw/K,base,m/2))
    t=np.minimum(1-unit,length)
    # If t>m/2, then t<=m, t<=3h/8. See README.md.
    coeff=np.where(m<=b,25/26,2.)
    return t,m,t*(m-coeff*t)

def solve(read,d=128,c=.02,*,R=1.,L=0.,pilot=.18,seed=None):
    if not isinstance(d,int) or d<16 or not 0<=c<=.02 or not 0<R<=1 or not 0<=L<=.5 or not 0<pilot<=1:raise ValueError
    n=(d//2-2)//2
    delta,h,B,b,E=constants(d,c,R,L)
    V,T=np.linalg.qr(np.random.default_rng(seed).standard_normal((d,2*n)),mode='reduced')
    V*=np.where(np.diag(T)<0,-1.,1.)
    V/=np.maximum(1.,np.linalg.norm(V,axis=0)*(1+8*np.finfo(float).eps))
    calls=0
    def obs(x):
        nonlocal calls
        calls+=1
        y=float(read(x))
        if not np.isfinite(y):raise ValueError('invalid report')
        return y
    def slope(w):
        return (obs(-R*w)-obs(R*w))/(2*R)
    s=[]
    for m in checkpoints(n)+[n]:
        s.extend(slope(V[:,i]) for i in range(len(s),m))
        if np.linalg.norm(s)>=1.16*B+np.sqrt(m+1)*E:break
    z=V[:,:m]@s
    rank=m
    if m<n:
        j=2*(n-m)-2
        U=simplex(j)
        W=V[:,m:m+j-1]
        y=np.array([obs(pilot*x) for x in (W@U).T])
        u=W@propose(y,U,pilot)
        z+=slope(u)*u
        rank=m+j-1
    norm=np.linalg.norm(z)
    v=z/norm if norm else V[:,0]
    t,marg,guar=step(obs(-h*v),obs(h*v),h,delta,b)
    assert calls==2*n+2
    return Result(t*v,calls,m,rank,float(marg),float(guar))
