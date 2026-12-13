"""Private one-batch rules and a one-reading safeguard. Requires only NumPy."""
from math import exp, log, log1p, lgamma, pi, sqrt
from functools import lru_cache
import numpy as np

def project(x):
    return x/max(1.,np.linalg.norm(x))

def frame(d,k,rng):
    if k<1 or k>d:raise ValueError("invalid frame size")
    Q,R=np.linalg.qr(rng.normal(size=(d,k)),mode='reduced')
    return Q*np.where(R.diagonal()<0,-1.,1.)

@lru_cache(None)
def tilt(k):
    if k==1:return 0.,4.
    j=np.arange(1,k+1,dtype=float)
    A=4*j*(k-j)/k
    B=4*j*j/k
    lo,hi=0.,1.
    for _ in range(64):
        r=(lo+hi)/2
        vals=A/(1-r)+B/(1+(k-1)*r)
        idx=vals.argmax()
        grad=A[idx]/(1-r)**2-B[idx]*(k-1)/(1+(k-1)*r)**2
        if grad<0:lo=r
        else:hi=r
    return r,float(vals.max())

def moment(d,t):
    if t*t>=d:return 0.
    return exp(log(2*sqrt(d)/(d-1))+lgamma(d/2)-.5*log(pi)
               -lgamma((d-1)/2)+.5*(d-1)*log1p(-t*t/d))

def threshold(d,c):
    h=5/8
    T=15/4
    L=1.5*h
    s=(2*c/h+2*L)/(T-2*L)
    D=(4-T)**2/6
    M=moment(d,s)
    alpha=min(D/5,T*M/16)
    return h,c/h+L*(s+2),alpha,T*M,D

def options(d,c,k,model='smooth',exact_radius=1.e-5):
    if not (d>=2 and 1<=k<=d//2 and c>=0 and model in ('smooth','quadratic','shift')):
        raise ValueError('invalid dimension, budget, error scale or model')
    if not 0<exact_radius<=1:raise ValueError('exact_radius must be positive and at most one')
    prior=lambda p:2-8*p/(4+3*p) if model=='smooth' else 2*(1-p)
    delta=c/sqrt(d)
    h=min(1.,sqrt(2*delta/.75)) if c else exact_radius
    table={'stay':(2.,0.),'forward':(prior(k/d)+k*(.75*h+2*delta/h)**2/8,h)}
    if k>=2:
        D=1.5*sqrt(k/(d-1)) if model=='smooth' else sqrt(9*k/(8*(d+2)))
        h=min(1.,sqrt(sqrt(k/d)*c/D)) if c else exact_radius
        table['center']=(prior((k-1)/d)+(D*h+sqrt(k/d)*c/h)**2/8,h)
        h,lam,alpha,tm,D0=threshold(d,c)
        table['threshold']=(2-min(D0/2,(k//2)/d*alpha*tm/8),h)
    if model=='shift':
        table['tilt']=(2*(1-k/d)+c*c*tilt(k)[1]/(8*d),1.)
    return table

def safeguard(read,z,delta):
    """One more observation. y(0) = 0. The unit ball is convex."""
    D=float(z@z)/2
    if D==0:return z
    U=read(z)+2*delta
    t=np.clip(1-U/D,0.,1.)
    return t*z

def probe(read,d,c,*,model='smooth',method='auto',safe=False,k=None,
          rng=None,exact_radius=1.e-5):
    """At most k new calls. Output is a NumPy vector, never an oracle value.

    model='shift' assumes Hessian 4I. 'quadratic' allows any constant
    Hessian in [I,4I]. 'smooth' uses no quadratic hypothesis.
    """
    k=d//2 if k is None else k
    if not 1<=k<=d//2:raise ValueError('invalid budget')
    if safe and k==1:return np.zeros(d)
    n=k-int(safe)
    table=options(d,c,n,model,exact_radius)
    if method=='auto':method=min(table,key=lambda s:table[s][0])
    if method=='stay':return np.zeros(d)
    if method=='soft' and (model!='shift' or n<2):raise ValueError('soft requires paired shifted queries')
    h=1. if method=='soft' else table[method][1]
    rng=np.random.default_rng() if rng is None else rng
    if method in ('threshold','soft'):
        Q=frame(d,n//2,rng)
        vals=np.array([read(-h*q)-read(h*q) for q in Q.T])
        if method=='soft':
            z=Q@(np.sign(vals)*np.maximum(abs(vals)/8-c/(4*sqrt(d)),0))
        else:
            _,lam,alpha,_,_=threshold(d,c)
            H=sqrt(d)*vals/(2*h)
            z=alpha/sqrt(d)*(Q@(np.sign(H)*(abs(H)>lam)))
    else:
        Q=frame(d,n,rng)
        if method=='tilt':
            r=tilt(n)[0]
            a,b=sqrt(1-r),sqrt(1+(n-1)*r)
            X=a*Q+(b-a)*Q.mean(axis=1,keepdims=True)
            y=np.array([(2-read(x))/4 for x in X.T])
            z=Q@((y-y.mean())/a+y.mean()/b)
        else:
            y=np.array([read(h*x) for x in Q.T])
            baseline=y.mean() if method=='center' else 1.25*h*h
            z=-Q@((y-baseline)/(4*h))
    z=project(z)
    return safeguard(read,z,c/sqrt(d)) if safe else z
