"""All mixtures, including arbitrary reacting error. No sampling.
Uses exact fractions for masses and pilot moment bounds, outward intervals
for the rectangular loss calculation, and the prior lower from noise_check.
"""
from math import factorial as fac,comb
from fractions import Fraction as Q
from private_upper import I,down,up
import numpy as np
from noise_check import A,E,B,h,C,rho,sigma,D,delta,inc,lower,upper
import time
def powers(a):
    # Use explicit multiplication, not generic power, for binary rounding.
    b=np.maximum(0.,np.maximum(a.l,-a.h))
    c=np.maximum(np.abs(a.l),np.abs(a.h))
    return I(np.maximum(0.,down(b*b)),up(c*c))
sq=powers
def between(lo,hi):return I(np.clip(lo,0,1),np.clip(hi,0,1))
def beta(a,b):return Q(fac(a-1)*fac(b-1),fac(a+b-1))
def moment(m,k):
    v=A/(rho*m)
    return (rho*m*m)**k*(1-v)**(31+2*k)*Q(fac(62),4**31*fac(30)*fac(31))*sum(
       comb(30,j)*beta(2*k+1+j,31)*(1+v)**(30-j)*(1-v)**j for j in range(31))
def mass_info(n,ws):
    # On [lo,hi], actual p density at most 1.009 times beta(31,32).
    # B(31.5,32.5)=pi(62)!(64)!/[4^63 31! 32! 63!].
    lowerB=Q('3.14159')*Q(fac(62)*fac(64),4**63*fac(31)*fac(32)*fac(63))
    ratio=Q('1.009')
    assert beta(31,32)/2 < ratio*lowerB
    lo=Q('.503');hi=Q('.86')
    rare=inc(lo**2,31,33)+inc(1-hi**2,32,32)
    masses=[];tail=[];left=[]
    for j in range(n):
        l=lo+(hi-lo)*j/n;u=lo+(hi-lo)*(j+1)/n
        left.append(float(l))
        wt=ratio*(inc(u*u,31,32)-inc(l*l,31,32))
        v=Q(1,2) if l*l<=Q(1,2)<=u*u else min((l*l,u*u),key=lambda x:abs(x-Q(1,2)))
        facbin=(I(4*v*(1-v))).sqrt()
        masses.append((I(wt)*facbin).h)
        t0=63*moment(u,0)
        t2=63*moment(u,2)
        t4=63*moment(u,4)+63*62*moment(u,2)**2
        chances=[min(1,t0)]
        for w in ws[1:]:
            chances.append(min(1,t0,t2/w**2,t4/w**4))
        tail.append([float(x) for x in chances])
    edge=np.array(left+[float(hi)])
    return (I(down(edge[:-1,None]),up(edge[1:,None])),np.array(masses),
            up(np.array(tail)),I(rare).h)
def hull(n):
    z=np.arange(n+1,dtype=float)
    return I(z[:-1],z[1:])/n
def lift(x):
    # On [E/sigma,infinity) this is the exact A minus B difference.
    def f(z):
        return I(sigma/2)*z-I(A/2+Q(1,24))-I('1.5')*sq((I(sigma)*z-I(B)).positive())
    point=I((B+Q(1,6))/sigma)
    a=f(I(x.l,x.l));b=f(I(x.h,x.h))
    return I(np.minimum(a.l,b.l),
        np.where((x.l<=point.h)&(x.h>=point.l),f(point).h,np.maximum(a.h,b.h)))
def loss_box(m,dc,q,w):
    # Broadcast over prior bins, length bins and signed pilot-error bins.
    e=I(D+w)
    d=e*(2*dc-1)
    zz=I(0.,np.maximum(0.,(sq(e)-sq(d)).h))
    L=(sq(m)-zz).sqrt()
    T=L+d
    assert np.min((L*I(sigma)).l)>I(E).h
    assert np.min((T+I(D)).l)>I(E/sigma).h
    assert np.max(T.h)<1.
    start=I(sigma*D/4)
    numerator=q*lift(L)-I(sigma)*(d+I(D))+start-I(0.,I(4*delta).h)
    denom=lift(T-I(D))-I(2*sigma*D+4*delta)+start
    denom=I(np.maximum(denom.l,I('.001').l),np.maximum(denom.h,I('.001').h))
    estimate=numerator/denom
    theta=between(estimate.l,estimate.h)
    k=1+3*sq(T)
    j=1+3*sq(L)
    shape=T*(I(C)-k)
    sb=d*I(C)*(1-3*T*L)/(j*k)
    b0=zz*sq(I(C))/sq(j)
    def risk(endpoint):
        frac=I(endpoint,endpoint)
        g=shape/(1+3*frac*sq(T))
        dh=frac*g
        ha=(zz+sq(d+dh))/2+I('1.5')*sq((I(E)-L*(T+dh)).positive())
        hb=(b0+j*sq(sb-(1-frac)*g/k))/2
        def extreme(y):
            u=I(y,y)
            return (1-u)*ha+u*hb-I(2*(1-C/4)**2)*u*(1-u)/(1+3*u)
        return np.maximum(extreme(q.l).h,extreme(q.h).h)
    return np.maximum(risk(theta.l),risk(theta.h)).max(axis=-1)
def sum_up(x):
    while x.shape[-1]>1:
        if x.shape[-1]%2:x=np.pad(x,((0,0),(0,1)))
        x=up(x[:,0::2]+x[:,1::2])
    return x[:,0]
def certify(n=192,nd=24,nq=160):
    assert __debug__
    ws=list(map(Q,['0','.002','.005','.01','.02','.035','.06']))
    m,wt,tail,rare=mass_info(n,ws)
    dc=hull(nd)
    qr=hull(nq)
    q=between(qr.l[:,None,None],qr.h[:,None,None])
    # Shift the excess by .011 so its omitted-bin lower bound is nonnegative.
    assert 2*(1-C/4)**2/9<Q('.011')
    shift=I('.011')
    last=np.zeros((nq,n))
    for i,w in enumerate(ws):
        val=up(shift.h+loss_box(m,dc,q,w))
        assert val.min()>=0 and np.all(np.isfinite(val))
        z=np.maximum(val,last)
        if not i:integ=val.copy()
        else:integ=up(integ+up(up(z-last)*tail[:,i-1]))
        last=z
        print('bias',float(w),'weighted envelope',np.max(sum_up(up(integ*wt))),flush=True)
    # Charge all larger bias and off-grid m events even when double-counted.
    rest=I('1.42')
    correction=up(rest.h*up(rare+sum_up(up(wt*tail[:,-1])[None])[0]))
    # Baseline means certified in noise_check.upper.
    base=I(Q(65,256))-I(Q(65,256)-Q('.253746'))*q
    risk=up(up(base.h[:,0,0]+sum_up(up(integ*wt)))+up(correction-shift.l))
    print('partition',n,nd,nq,'exception charge',correction,'max bound',risk.max(),
          'interval',np.argmax(risk),'min bound',risk.min())
    return np.max(risk)
if __name__=='__main__':
    upper()
    result=certify()
    assert result<.25480 and lower()>Q('.25480')
