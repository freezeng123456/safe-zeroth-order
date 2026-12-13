"""A 64-value rule with a safeguard at each interpolation knot. Known c in [0,.02]."""
from pathlib import Path
import numpy as np
tab=np.loadtxt(Path(__file__).with_name("policy.tsv"),dtype=int)
assert tab.shape==(6,21) and np.min(tab[:3])>=0 and np.max(tab[:3])<=1000 and np.abs(tab[3:]).max()<=490
S,g=.96,.09
D=.5*(S*S+g*g)
allowance=.003541

def action(T,report):
    T=np.minimum(T,.95)
    J=D-report
    t=S*T
    a=1.5*t-1.5*(np.maximum(0.,t-.233)**2-np.maximum(0.,t-.233-1/6)**2)
    G=np.maximum(.04,1.5*t-1.5*np.maximum(0.,t-.541)**2-a)
    z=np.clip(10*(J-a)/G+5,0.,20.)
    j=np.minimum(19,np.floor(z).astype(int))
    x=np.clip((T-.63)/.07,0.,2.)
    i=np.minimum(1,np.floor(x).astype(int))
    r=x-i
    k=1+3*T*T
    def knot(l):
        f=((1-r)*tab[i,l]+r*tab[i+1,l])/1000
        b=((1-r)*tab[i+3,l]+r*tab[i+4,l])/5000
        s=T*((1-f)*np.maximum(1.,2.199/k)+f*np.minimum(1.5,3.123/k))
        h=np.where(l==0,.525,np.maximum(.525,a+G*(l-6)/10))-allowance
        frac=s/S
        rad=1-np.sqrt(np.maximum(0.,1+.5*frac*(D*frac-h)))
        return s,np.clip(b,frac*g-rad,frac*g+rad)
    s,b=knot(j)
    u,v=knot(j+1)
    # The fallback retains the safe part of the diagnostic segment.
    frac=np.clip((J-allowance)/(2*D),0.,1.)
    return (np.where(J<.525,S*frac,s+(z-j)*(u-s)),
            np.where(J<.525,g*frac,b+(z-j)*(v-b)))

def solve(read,rng=None):
    if rng is None:rng=np.random.default_rng()
    V,H=np.linalg.qr(rng.normal(size=(128,63)),mode='reduced')
    V*=np.where(H.diagonal()<0,-1.,1.)
    coeff=np.array([(.405-read(.9*v))/1.35 for v in V.T])
    T=np.linalg.norm(coeff)
    u=V@(coeff/T) if T else V[:,0]
    v=rng.normal(size=128)
    for _ in range(2):v-=V@(V.T@v)
    v/=np.linalg.norm(v)
    s,b=action(T,read(S*u+g*v))
    return s*u+b*v
