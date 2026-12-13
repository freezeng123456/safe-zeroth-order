"""Diagnostics only on the prior d=128 sample. No held-out data."""
from pathlib import Path
import sys,csv
import numpy as np
from numpy.linalg import norm
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/'transfer'),str(base)]
import run as old
from recursive import plan
from probe import frame
from split import clip_to,complement
D,K=128,64
Z=np.zeros(D)
def getgrad(name,seed,i):
    rng=np.random.default_rng([seed,i,int(name!='Cycle'),0])
    rng.choice([-1,1])
    B=frame(D,D,rng)
    if name=='Cycle':
        u=B@((np.sqrt(.9)*(-1.)**np.arange(D)+np.sqrt(.1))/np.sqrt(D))
        def grad(x):
            q=B.T@(x-u)
            return B@(q+.75*(2*q-np.roll(q,1)-np.roll(q,-1)))
    else:
        C=frame(D,D,rng)
        u=rng.normal(size=D)
        u*=(.02 if name=='Near' else 1.)/norm(u)
        t=2*np.sqrt(D)
        def grad(x):
            z=x-u
            return z+(1.5/t)*sum(Q@np.tanh(t*(Q.T@z)) for Q in (B,C))
    return grad

def blocks(g,J):
    U=np.empty((D,0))
    L=[]
    for G in np.split(g,J,axis=1):
        G=G.copy()
        for _ in range(2): G-=U@(U.T@G)
        V,T=np.linalg.qr(G,mode='reduced')
        V*=np.where(T.diagonal()<0,-1.,1.)
        L.append(V)
        t=np.ones(V.shape[1])/np.sqrt(V.shape[1])
        t[-1]-=1
        t/=norm(t)
        U=np.column_stack([U,V[:,:-1]-2*np.outer(V@t,t[:-1])])
    return L

def calc(F,sgn,grad,L,betas,shift,cap,h=0,c=0.):
    read=old.Oracle(F,sgn,c)
    x=Z
    for j,(V,b) in enumerate(zip(L,betas)):
        z=x if shift else Z
        if h:
            y=np.array([read(z+h*v) for v in V.T])/h
        else:y=V.T@grad(z)
        x=x+(b/4)*(V@(y.mean()-y))
        if cap:x=clip_to(x,cap)
    if h: assert read.calls==K
    return F(x)

def replay():
    seed=int((base/'transfer'/'seed.txt').read_text())
    ref={(r['shape'],int(r['draw']),float(r['c']),r['method']):float(r['gap']) for r in csv.DictReader((base/'transfer'/'outcomes.csv').open())}
    rows=[]
    for shape in old.SHAPES:
        for i in range(old.N):
            F,sign,g=old.instance(shape,seed,i)
            grad=getgrad(shape,seed,i)
            test=np.linspace(-.05,.04,D)
            assert abs((F(test+1.e-5*g[:,0])-F(test-1.e-5*g[:,0]))/2.e-5-grad(test)@g[:,0])<1.e-5
            U=blocks(g,1)
            for J,label in ((2,'Two'),(4,'Default')):
                L=blocks(g,J)
                beta=plan(D,0,J)['betas']
                def ev(*args):return calc(F,sign,grad,*args)
                def fix(*args):return ev(U,[1.2],False,*args)
                def feed(*args):return ev(L,beta,True,*args)
                def stay(*args):return ev(L,beta,False,*args)
                # Pathwise telescope for raw ideal directions and differential clipping.
                f=fix(None)
                cut=ev(L,[1.2]*J,False,None)
                sched=stay(None)
                mov=feed(None)
                clip=feed(.99)-fix(1.)
                for c in old.NOISE:
                    h=plan(D,c,J)['radius']
                    hf=h if c else 1/D
                    rad=feed(.99,h)-fix(1.,hf)
                    alg=feed(.99,h,c)
                    flat=fix(1.,hf,c)
                    basegap=stay(.99,h,c)
                    same=ev(L,[1.2]*J,False,.99,h,c)
                    assert max(abs(alg-ref[shape,i,c,label]),abs(flat-ref[shape,i,c,'Fixed']))<1.e-12, (shape,i,J,c,alg,ref[shape,i,c,label],flat,ref[shape,i,c,"Fixed"])
                    row=dict(shape=shape,draw=i,J=J,c=c,span=cut-f,step=sched-cut,shift=mov-sched,
                         caps=clip-(mov-f),radius=rad-clip,error=(alg-flat)-rad,total=alg-flat,
                         observed_layout=same-flat,observed_step=basegap-same,observed_shift=alg-basegap,
                         penalty_fb=alg-feed(.99,h),penalty_fixed=flat-fix(1.,hf))
                    assert abs(sum(list(row.values())[4:10])-row['total'])<1.e-12
                    rows.append(row)
    with open('replay.csv','x') as fp:
        w=csv.DictWriter(fp,rows[0]); w.writeheader(); w.writerows(rows)
    for s in old.SHAPES:
        for J in (2,4):
            for c in old.NOISE:
                a=np.array([list(r.values())[4:] for r in rows if (r['shape'],r['J'],r['c'])==(s,J,c)])
                print(s,J,c,' '.join('%s %+.6f(%.6f)'%(k,m,e) for k,m,e in zip(list(rows[0])[4:],a.mean(0),a.std(0,ddof=1)/np.sqrt(len(a)))))
if __name__=='__main__':replay()
