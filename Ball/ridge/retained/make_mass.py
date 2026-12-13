"""Certified marginal probability enclosures for checking the rounded policy."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from continuum_check import *
def floor_int(x):
    return x.numerator//x.denominator
def interval(x):
    if x==0:return 0.,0.
    return down(float(x)),up(float(x))
def make(n,nz):
    ws=list(map(Q,['0','.004','.012','.035','.060']))
    m,wt,tail,rare=mass_info(n,ws)
    # Actual density is sqrt(p(1-p)) times beta(31,32)/beta(31.5,32.5).
    from math import isqrt
    beta_hi=Q('3.14160')*Q(fac(62)*fac(64),4**63*fac(31)*fac(32)*fac(63))
    ratio=beta(31,32)/beta_hi
    den=10**20
    low=[]
    for j in range(n):
        l=Q('.503')+Q('.357')*j/n
        h=l+Q('.357')/n
        p=min(l*l*(1-l*l),h*h*(1-h*h))
        root=Q(isqrt(floor_int(den*den*p)),den)
        low.append(interval((inc(h*h,31,32)-inc(l*l,31,32))*root*ratio)[0])
    with open('mass%d.dat'%n,'w') as f:
        print(n,len(ws),up(rare),file=f)
        for j in range(n):
            print(m.l[j,0],m.h[j,0],low[j],wt[j],*tail[j],file=f)
    # Include both tails in enlarged last bins.
    x=[Q(-1)]+[Q(i,nz) for i in range(1-(nz*3//5),nz*3//5)]+[Q(1)]
    with open('axis%d.dat'%nz,'w') as f:
        print(len(x)-1,file=f)
        for a,b in zip(x,x[1:]):
            mass=inc((1+b)/2,32,32)-inc((1+a)/2,32,32)
            print(interval(a)[0],interval(b)[1],*interval(mass),file=f)
if __name__=='__main__':make(*map(int,sys.argv[1:]))

