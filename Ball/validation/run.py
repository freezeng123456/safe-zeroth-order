"""Frozen near-origin comparison. Run in this directory."""
from pathlib import Path
import sys, csv
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from probe import frame,options,project,safeguard
import numpy as np
from math import sqrt
d=64
k=32
c=.5
delta=c/sqrt(d)
seed=int(Path('seed.txt').read_text())
rows=[]
for num,stream in enumerate(np.random.SeedSequence(seed).spawn(192)):
    rng=np.random.default_rng(stream)
    family=('Rotated','Radial')[num%2]
    r=10**rng.uniform(-2,0)
    u=r*frame(d,1,rng)[:,0]
    shift=delta*rng.choice([-1,1])
    if family=='Rotated':
        B=frame(d,d,rng)
        eig=rng.uniform(1,4,d)
        def f(x):return .5*float(eig@((B.T@(x-u))**2))
    else:
        def f(x):
            t=np.linalg.norm(x-u)
            return .5*t*t+1.5*max(t-.15,0.)**2
    base=f(np.zeros(d))
    Q=frame(d,k,rng)
    def read(x):
        assert np.linalg.norm(x)<=1+1.e-12
        return f(x)-base+shift+delta*(1 if x@u>=0 else -1)
    def candidate(n):
        h=options(d,c,n)['center'][1]
        P=Q[:,:n]
        y=np.array([read(h*q) for q in P.T])
        return project(-P@(y-y.mean())/(4*h))
    full=candidate(k)
    z=candidate(k-1)
    y=read(z)
    hard=z if y+2*delta<=0 else np.zeros(d)
    safe=safeguard(lambda point:y,z,delta)
    assert f(safe)<=base+1.e-12 and f(hard)<=base+1.e-12
    assert f(safe)<=f(z)+max(4*delta-.5*(z@z),0.)+1.e-12
    for method,p in [('Center32',full),('Candidate31',z),('Accept',hard),('Segment',safe)]:
        loss=f(p)
        rows.append([family,num,r,method,base,loss,loss-base,int(y+2*delta>0 and np.linalg.norm(p)>1.e-12)])
with open('outcomes.csv','w') as out:
    w=csv.writer(out)
    w.writerow(['family','id','radius','method','initial','loss','change','move_if_hard_stops'])
    w.writerows(rows)
with open('summary.csv','w') as out:
    w=csv.writer(out)
    w.writerow(['family','range','method','n','mean','worst','mean_change','worse','better','move_if_hard_stops'])
    for family in ['Rotated','Radial','All']:
        for near in [True,False]:
            for method in ['Center32','Candidate31','Accept','Segment']:
                R=[r for r in rows if (r[0]==family or family=='All') and (r[2]<.25)==near and r[3]==method]
                a=np.array([r[5:] for r in R])
                w.writerow([family,'near' if near else 'far',method,len(a),*np.round([a[:,0].mean(),a[:,0].max(),a[:,1].mean()],7),
                            sum(a[:,1]>1.e-12),sum(a[:,1]<-1.e-12),int(a[:,2].sum()) if method=='Segment' else ''])
print('All',len(rows)//4,'instances passed both inequalities.')
