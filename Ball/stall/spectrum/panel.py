"""Shared setup of the precommitted test."""
from pathlib import Path
import csv
import numpy as np
D=.02592
def table(file,rows):
    with open(file,'w') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
class Base:
    def __init__(self,gap,lam,beta,name):
        self.q=1
        self.beta=beta
        self.lam=lam
        self.name=name
        self.star=np.array([np.sqrt(2*gap/lam)])
    def phi(self,w):
        t=w[...,0]
        return (.5*(self.lam-self.beta)*t-self.lam*self.star[0])*t
    def grad(self,w):return (self.lam-self.beta)*w-self.lam*self.star
def families(d,gap):
    import blind
    return [Base(gap,1,1,'iso1'),Base(gap,4,4,'iso4'),Base(gap,1,2.86,'soft')]+list(blind.families(d,gap))
def configs():
    for d in [128,64,192,256]:
        for gap in ([D,.00648,.00162] if d==128 else [D]):
            main=d==128 and gap==D
            laws=('exact','midpoint','alternating')+(('adverse',) if d==128 else ())
            yield d,gap,512 if main else 128,laws
def frame(d,q,N):
    import controls
    rng=np.random.default_rng(int(Path('seed.txt').read_text())+d*100000+q*100+N)
    X=rng.normal(size=(N,d,q))
    U,R=np.linalg.qr(X,mode='reduced')
    S=U*np.sign(np.diagonal(R,axis1=-2,axis2=-1))[:,None,:]
    if d==128 and N==512:
        for rep in range(12):S[rep]=controls.frame(q,rep)
    return S
