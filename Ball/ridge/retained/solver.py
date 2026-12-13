"""64-value rule for the profile continuum, with fresh coordinate in last site."""
from pathlib import Path
import numpy as np
table=np.loadtxt(Path(__file__).with_name('policy.tsv'),dtype=int)
assert table.shape==(6,21) and np.min(table[:3])>=0 and np.max(table[:3])<=1000 and np.abs(table[3:]).max()<=490

def interp(T,w):
    """Two continuous response curves on the same knots."""
    x=np.clip((T-.63)/.07,0.,2.)
    i=np.minimum(1,np.floor(x).astype(int))
    r=x-i
    z=np.clip(10*w+5,0.,20.)
    j=np.minimum(19,np.floor(z).astype(int))
    a=z-j
    def line(k):
        return (1-a)*table[k,j]+a*table[k,j+1]
    return ((1-r)*line(i)+r*line(i+1))/1000,((1-r)*line(i+3)+r*line(i+4))/5000

def action(T,report):
    T=np.minimum(T,.95)
    t=.96*T
    pa=1.5*t-1.5*(np.maximum(0.,t-.233)**2-np.maximum(0.,t-.233-1/6)**2)
    pb=1.5*t-1.5*np.maximum(0.,t-.541)**2
    w=(.5*(.96**2+.16**2)-report-pa)/np.maximum(.04,pb-pa)
    f,b=interp(T,w)
    k=1+3*T*T
    s=T*((1-f)*np.maximum(1.,2.199/k)+f*np.minimum(1.5,3.123/k))
    return s,b

def solve(read,rng=None):
    if rng is None:rng=np.random.default_rng()
    V,M=np.linalg.qr(rng.normal(size=(128,63)),mode='reduced')
    V*=np.where(M.diagonal()<0,-1.,1.)
    coeff=np.array([(.405-read(.9*v))/1.35 for v in V.T])
    T=np.linalg.norm(coeff)
    u=V@(coeff/T) if T else V[:,0]
    v=rng.normal(size=128)
    for _ in range(2):v-=V@(V.T@v)
    v/=np.linalg.norm(v)
    s,b=action(T,read(.96*u+.16*v))
    return s*u+b*v
