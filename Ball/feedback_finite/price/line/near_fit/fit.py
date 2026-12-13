"""Reproduce all 2,560 noisy near stalls and save explicit quadratic witnesses.

From workspace root, source work/env.sh and export PYTHONPATH="$PWD/work/scipy_pkg".
Run "$PY" outputs/Ball/feedback_finite/price/line/near_fit/fit.py.
No optimization software is involved in the fit or its separate verification.
"""
from pathlib import Path
import sys
import os
from hashlib import sha256
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
from replay import observe
from eval_line import sample, frame, families, names, laws, trial
from calibrate import pilot, tilt
d, n, m = 128,256,63
h = .1
delta = .02/np.sqrt(d)
a,b=tilt(m, True)
T=a*np.eye(m)+(b-a)/m
I=np.eye(m)

def archived():
    for manifest in ('design.sha256','panel.sha256','seed.sha256'):
        for row in Path(manifest).read_text().splitlines():
            hh,path = row.split()
            assert sha256(Path(path).read_bytes()).hexdigest()==hh
    rng=np.random.default_rng(int(Path('seed.txt').read_text()))
    for radius, count in [(1.,1024),(.02,256)]:
        for obj in families(radius):
            S=sample(d,obj.q,count,rng)
            if radius==1.:continue
            for rep in range(12):S[rep]=frame(obj.q,rep)
            with np.load(f'raw/128_{radius}_{obj.name}.npz') as data:
                D=data['D']
                assert list(data['names'])==names and tuple(data['laws'])==laws
            for li,law in enumerate(laws):
                if law=='exact':continue
                assert np.array_equal(trial(d,S,obj,law),D[li])
                X,trace=observe(S,obj,law)
                assert np.all(X['Cal']==0.)
                y=np.hstack([t[3] for t in trace[:2]])
                v,G,E=pilot(y[:,:m],h,delta)
                r=np.minimum(1.,.5*G)
                assert np.all(r*r==trace[1][1][:,0])
                A=np.empty((n,m,m+1))
                A[:,:,:m]=h*T
                A[:,:,m]=r[:,None]*v
                yield obj.name,law,obj,S,y,A

def intervals(y,A):
    rr = (A*A).sum(axis=1)
    lo = np.c_[-np.full(len(A),delta),y-2*rr-delta]
    hi = np.c_[ np.full(len(A),delta),y-.5*rr+delta]
    return lo,hi

def fit(y,A):
    """Only uses reported values and paid sites in the untilted frame."""
    lo,hi=intervals(y,A)
    t=.5*(lo.max(axis=1)+hi.min(axis=1))
    lam=np.clip(2*(y-t[:,None])/(A*A).sum(axis=1),1.,4.)
    u=A[:,:,-1]
    v=u/np.linalg.norm(u,axis=1)[:,None]
    P=I-v[:,:,None]*v[:,None,:]
    C=np.concatenate((P,v[:,None,:]),axis=1)
    H=C.swapaxes(1,2)@(lam[:,:,None]*C)
    predicted=t[:,None]+.5*np.sum(A*(H@A),axis=1)
    worst=np.maximum(np.abs(t),np.max(np.abs(y-predicted),axis=1))
    assert np.all(worst<delta-4.e-6)
    return t,lam,u,delta-worst

if __name__=='__main__':
    out={k:[] for k in ['shape','law','rep','y','t','lam','u','margin']}
    for shape,law,obj,S,y,A in archived():
        t,lam,u,margin=fit(y,A)
        for key,value in zip(out,([shape]*n,[law]*n,np.arange(n),y,t,lam,u,margin)):
            out[key].append(value)
        print(shape,law,n,'minimum margin',margin.min())
    data={k:np.concatenate(v) for k,v in out.items()}
    assert len(data['t'])==2560
    np.savez_compressed(HERE/'witnesses.npz',pilot=h*T,**data)
