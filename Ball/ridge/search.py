"""Projected direction and robust length search, with a shared linear region."""
from math import sqrt
import numpy as np

def length_search(read,j,mode):
    """read maps length in [0,1] to its scalar report. y(0)=0 was supplied."""
    hist=[(0.,0.)]
    def buy(s):
        value=read(s)
        hist.append((value,s))
        return value
    if mode=='grid' and j>=1:
        for i in range(1,j+1):buy(i/j)
    elif mode=='golden' and j>=3:
        buy(1.)
        b=(sqrt(5.)-1.)/2
        left,right=0.,1.
        x=1-b
        y=b
        fx=buy(x)
        fy=buy(y)
        for i in range(j-2):
            if fx<=fy:
                right,y,fy=y,x,fx
                if i<j-3:
                    x=right-b*(right-left)
                    fx=buy(x)
            else:
                left,x,fx=x,y,fy
                if i<j-3:
                    y=left+b*(right-left)
                    fy=buy(y)
    else:raise ValueError('need grid with j>=1 or golden with j>=3')
    assert len(hist)==j+1
    return min(hist)[1]

def reserve(d,k,h,c,rho,mode='grid'):
    """Minimize the guarantee's rank, pilot and search terms over eligible costs."""
    if k>d or h<=0 or c<0 or not 0<rho<=1:raise ValueError
    delta=c/sqrt(d)
    gamma=(sqrt(5.)-1.)/2
    if mode=='grid':start,add=1,lambda j:.5/j**2+2*delta
    elif mode=='golden':start,add=3,lambda j:2*delta+max(.5*gamma**(2*(j-1)),2*delta/gamma)
    else:raise ValueError
    if k<=start:raise ValueError('too few calls')
    val,j=min((h*h*j/(2*d)+4*delta**2*(k-j)/rho**2+add(j),j) for j in range(start,k))
    return j,val

def optimize(read,d,k,h,c,rho,*,mode='grid',j=None,rng=None):
    """Return an action after exactly k paid readings plus the supplied zero."""
    if j is None:j=reserve(d,k,h,c,rho,mode)[0]
    if not 1<=j<k<=d or h<=0 or not 0<rho<=1 or c<0:raise ValueError
    if mode not in ('golden','grid') or (mode=='golden' and j<3):raise ValueError
    if rng is None:rng=np.random.default_rng()
    V,G=np.linalg.qr(rng.normal(size=(d,k-j)),mode='reduced')
    V*=np.where(G.diagonal()<0,-1.,1.)
    proj=np.array([(.5*rho*rho-read(rho*v))/(rho*h) for v in V.T])
    length=np.linalg.norm(proj)
    direction=V@(proj/length) if length else V[:,0]
    return direction*length_search(lambda s:read(s*direction),j,mode)
