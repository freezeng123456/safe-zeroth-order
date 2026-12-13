"""Exact in-law simulation for F(||x||^2,S'x) with q fixed orthogonal features."""
from forecast import *
from pathlib import Path
from methods import radial
import sys,time
from collections import defaultdict

class Tape:
    def __init__(self,seed,draw_start,d,q,n):
        self.d,self.q=d,q
        self.n=n
        self.rng=rng=np.random.default_rng([seed,d,draw_start,q])
        self.sign=rng.choice([-1.,1.],n)
        V,A=np.linalg.qr(rng.normal(size=(n,d,q)),mode='reduced')
        self.V=V*np.sign(A.diagonal(axis1=1,axis2=2))[:,None,:]
        self.active={}
    def block(self,start,b):
        key=(start,b)
        if key not in self.active:
            n,q,d=self.n,self.q,self.d
            j=start+b-1
            A=self.V[:,:j]
            L=np.linalg.cholesky(np.eye(q)[None]-A.transpose(0,2,1)@A)
            Z=self.rng.normal(size=(n,q))
            mean=(L@Z[:,:,None])[:,:,0]/np.sqrt((Z*Z).sum(axis=1)+self.rng.chisquare(d-j-q,n))[:,None]
            C=np.concatenate([A[:,start:],mean[:,None,:]],axis=1)
            u=np.ones(b)/np.sqrt(b)
            u[-1]-=1.
            u/=np.linalg.norm(u)
            self.active[key]=C-2*u[None,:,None]*np.einsum('i,nij->nj',u,C)[:,None]
        return self.active[key]

class Oracle:
    def __init__(self,F,tape,c,record=False):
        self.F=F
        self.delta=c/np.sqrt(tape.d)
        self.base=F.value(np.zeros(tape.n),np.zeros((tape.n,tape.q)))
        self.last=self.base
        self.offset=tape.sign*self.delta
        self.k=tape.d//2
        self.calls=0
        self.peak=np.zeros_like(self.base)
        self.data=[] if record else None
    def read(self,R,W):
        a=self.F.value(R,W)
        assert a.ndim==2 and np.all(np.isfinite(a)) and np.max(R)<1+1.e-11
        self.peak=np.maximum(self.peak,np.sqrt(np.max(R,axis=1)))
        z=np.concatenate([self.last[:,None],a[:,:-1]],axis=1)
        y=a+(self.offset-self.base)[:,None]+np.where(a<=z,self.delta,-self.delta)
        self.last=a[:,-1]
        self.calls+=a.shape[1]
        assert self.calls<=self.k
        if self.data is not None:self.data.append(y)
        return y

def solve(tape,F,c,m,record=False):
    d=tape.d
    b,t,h,cap,move=layout(d,c,m)
    oracle=Oracle(F,tape,c,record)
    R=np.zeros(tape.n)
    W=np.zeros((tape.n,tape.q))
    n=0
    for j,(count,T) in enumerate(zip(b,t)):
        V=tape.block(n,count)
        n+=count-1
        A=R if move else R*0.
        U=W if move else W*0.
        if m=='Reflect' and j:
            U=np.where((2*y.mean(axis=1)/.09<2.5)[:,None],-U,U)
        h=.30 if m=='Reflect' and j==0 else layout(d,c,m)[2]
        y=oracle.read(A[:,None]+h*h,U[:,None]+h*V)
        step=T/h*(y.mean(1)[:,None]-y)
        R=R+np.einsum('ij,ij->i',step,step)
        W=W+np.einsum('ni,nij->nj',step,V)
        if m=="Reflect":cap=.80 if j==0 else 1.
        s=cap/np.maximum(np.sqrt(R),cap)
        R=R*s*s
        W=W*s[:,None]
    if m in ('Ray','Safe'):
        r=np.sqrt(R)
        unit=W/np.maximum(r[:,None],1.e-300)
        unit[r==0]=V[r==0,0]
        y0=oracle.read(R[:,None],W[:,None,:])[:,0]
        delta=oracle.delta
        if m=='Ray':
            u=r+offset(d,delta,r)
            y1=oracle.read((u*u)[:,None],(unit*u[:,None])[:,None,:])[:,0]
            r=correct(d,delta,r,y0,y1)
        else:r=safety(delta,r,y0)
        W=unit*r[:,None]
        R=r*r
    assert oracle.calls==d//2-(2 if m=='Trim' else 0)
    assert np.max(R)<=1+1.e-11 and np.max(np.sum(W*W,axis=1)-R)<1.e-10
    gap=F.value(R,W)
    assert np.min(gap)>-1.e-10 and np.max(gap)<8+1.e-10
    if record:return gap,np.column_stack(oracle.data)
    return gap,oracle.peak,np.sqrt(R),oracle.base

def records(shapes,seed,d,n,start):
    out={}
    for i,F in enumerate(shapes):
        tape=Tape(seed+2*i,start,d,len(F.u),n)
        for c in NOISE:
            for m in METHODS:
                gap,peak,norm,base=solve(tape,F,c,m)
                out[F.name,c,m]=np.stack((gap,peak,norm,base),axis=1)
    return out
def run(shapes,seed,folder):
    folder=Path(folder)
    folder.mkdir()
    for d in DIMS:
        t=time.time()
        N={64:1024,128:2048,192:1024,256:1024,512:512,1024:512,4096:256}[d]
        data=defaultdict(list)
        for start in range(0,N,128):
            for k,v in records(shapes,seed,d,128,start).items():data[k].append(v)
        values=np.stack([np.concatenate(v) for v in data.values()])
        np.savez_compressed(folder/f'{d}.npz',labels=np.array(list(data)),values=values)
        print('d',d,'draws',N,'sec',round(time.time()-t,2),'shape',values.shape,flush=True)
if __name__=='__main__':
    from withheld import suite
    run(known()+suite(),int(Path('seed.txt').read_text()),'draws')
