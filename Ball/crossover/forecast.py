"""Pre-data finite-dimensional forecast on fixed-feature objectives.
No optimizer, learner tape, test draws or observed outcomes are used.
"""
import numpy as np
from methods import setup,correct,offset,safety
import csv
from functools import lru_cache
DIMS=(64,128,192,256,512,1024,4096)
NOISE=(0.,.02)
METHODS=['Fixed','Long','Trim','Safe','Ray','Reflect']+[f'{x}{j}' for j in (2,4) for x in ('Stay','Sched','Move','Rec')]
PAIRS=[(m,'Fixed') for m in METHODS[1:]]+[('Ray','Trim'),('Ray','Safe'),('Reflect','Move2')]+[(m,'Long') for m in ('Reflect','Rec2','Rec4','Move2','Ray')]+[
    (f'{m}{j}',f'{n}{j}') for j in (2,4) for m,n in (
     ('Sched','Stay'),('Rec','Sched'),('Move','Stay'),('Rec','Move'))]
class Signal:
    def __init__(self,name,bulk,signal,r=1.):
        self.name=name
        self.m=bulk
        self.l=signal
        self.u=np.array([r])
    def value(self,R,w):
        z=w[...,0]
        return (.5*self.m*(R-z*z)+.5*self.l*(z-self.u[0])**2)
    def pull(self,R,w):
        return self.l*self.u+(self.m-self.l)*w
def known():
    return [Signal('Low',4.,1.),Signal('High',1.,2.5),Signal('Sphere',4.,4.,.75),Signal('Twin',1.,4.,.25)]
def layout(d,c,m):
    if m=="Reflect":
        b,_,h,cap=setup(d,c,2)
        return b,[.3,.3],.10,1.,True
    j=int(m[-1]) if m[-1].isdigit() else 1
    b,t,h,cap=setup(d,c,j)
    if m=='Long':t=[.4]
    if j==1:b=[b[0]-dict(Trim=2,Ray=2,Safe=1).get(m,0)]
    if m.startswith(('Stay','Move')):t=[.3]*j
    move=m.startswith(('Move','Rec'))
    return b,t,h,cap,move

@lru_cache(None)
def geometry(d,q,ranks):
    """Second-order delta method. Rows in symmetric pairs around the mean."""
    p=np.array(ranks)/d
    eye=np.eye(q)
    mu=p[:,None,None]*eye
    S=np.diag(p)-np.outer(p,p)
    K=(np.einsum('ac,bd->abcd',eye,eye)+np.einsum('ad,bc->abcd',eye,eye)
       -2/d*np.einsum('ab,cd->abcd',eye,eye))
    cov=np.kron(S,K.reshape(q*q,q*q))*d/((d+2)*(d-1))
    vals,vec=np.linalg.eigh(cov)
    mask=vals>1.e-15
    dirs=(vec[:,mask]*np.sqrt(vals[mask])).T.reshape(-1,len(ranks),q,q)
    h=.03
    mats=np.concatenate([mu[None],mu+h*dirs,mu-h*dirs])
    return p,mats,h
def average(x,h):
    return x[0]+np.sum(x[1:]-x[0])/(2*h*h)
def predict(F,d,c,m):
    q=len(F.u)
    b,t,h,cap,move=layout(d,c,m)
    p,M,dh=geometry(d,q,tuple(r-1 for r in b))
    R=np.zeros(len(M))
    W=np.zeros((len(M),q))
    dot=lambda a,b:np.einsum('ij,ij->i',a,b)
    for j,T in enumerate(t):
        A=R if move else R*0
        w=W if move else W*0
        if m=='Reflect' and j:
            origin=np.zeros_like(w)
            idx=2*(F.value(0*A+.09,origin)-F.value(0*A,origin))/.09
            w=np.where((idx<2.5)[:,None],-w,w)
        h=.30 if m=='Reflect' and j==0 else layout(d,c,m)[2]
        B=c/h
        g=np.broadcast_to(F.pull(A+h*h,w),w.shape)
        a=np.sqrt(dot(g,g))
        alpha=1-B/(np.sqrt(np.pi)*np.maximum(a,1.e-15))
        u=g*alpha[:,None]
        v=np.einsum('nij,nj->ni',M[:,j],u)
        R=R+T*T*(dot(u,v)+p[j]*B*B*(1-1/np.pi))
        W=W+T*v
        if m=="Reflect":cap=.80 if j==0 else 1.
        s=cap/np.maximum(np.sqrt(np.maximum(R,0.)),cap)
        R=R*s*s
        W=W*s[:,None]
    if m in ('Safe','Ray'):
        delta=c/np.sqrt(d)
        r=np.sqrt(R)
        unit=W/np.maximum(r[:,None],1.e-15)
        val=F.value(R,W)
        # Proposed distant point is assumed to improve on the last zero-centered probe.
        v=val-F.value(np.zeros_like(R),0*W)+delta
        out=0
        for e in (-1,1):
            y=v+delta*e
            if m=='Ray':
                a=offset(d,delta,r)
                alt=F.value((r+a)**2,(r+a)[:,None]*unit)
                ya=alt-val+v-delta+delta*(e+np.where(alt<=val,1.,-1.))
                u=correct(d,delta,r,y,ya)
            else:u=safety(delta,r,y)
            out+=.5*F.value(u*u,unit*u[:,None])
    else:out=F.value(R,W)
    return average(out,dh),out[0]
def save(path,rows):
    with open(path,'x',newline='') as fp:
        w=csv.DictWriter(fp,rows[0]); w.writeheader(); w.writerows(rows)
def forecasts(fns,file):
    rows=[]
    for F in fns:
        for d in DIMS:
            for c in NOISE:
                data={m:predict(F,d,c,m) for m in METHODS}
                for m,n in PAIRS:
                    v=data[m][0]-data[n][0]
                    rows.append(dict(shape=F.name,d=d,c=c,method=m,minus=n,forecast=v,
                        plugin=data[m][1]-data[n][1],gap=data[m][0]))
    save(file,rows)
if __name__=='__main__':forecasts(known(),'known_prediction.csv')
