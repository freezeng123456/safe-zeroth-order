"""Independent stress checks of renew.solve, its scored pathwise lemma and safety.
Run from workspace: source work/env.sh; export PYTHONPATH="$PWD/work/scipy_pkg"
"$PY" outputs/Ball/stall/stop/audit.py > outputs/Ball/stall/stop/audit.log
"""
import collections
import hashlib
import pathlib
import numpy as np
from scipy.integrate import quad
from scipy.special import betaln
import renew

d=128
k=64
D=.02592
rng=np.random.default_rng(264784240932)
A=np.linalg.qr(rng.standard_normal((d,d)))[0]
u=rng.normal(size=d)
u/=np.linalg.norm(u)
# All zero-based objectives use the orthogonal coordinates z=A @ x. The
# linear term is -g.x. Thus ||argmin|| <= ||g|| by strong convexity.
# For the hard spectrum the minimum curvature is 3, allowing larger g.
grid=np.linspace(1.,4.,d)
edges=np.resize([1.,4.],d)
signs=rng.choice([-1.,1.],d)
def curved(z,tag):
    if tag=='edges':return .5*z@(edges*z)
    if tag=='grid':return .5*z@(grid*z)
    if tag=='hard':return .5*z@((3.+(grid-1.)/3)*z)
    if tag=='sin':return 1.25*(z@z)+.25*(signs@(z-np.sin(z)))  # Hessian Lip .25
    if tag=='hinge':
        s=np.maximum(0.,z*signs) # curvature 4 to one side, 1 on the other
        return .5*(z@z)+1.5*(s@s)
    if tag=='tanh':
        r=z*15
        return 1.25*(z@z)+1.5/225*np.sum(r-np.tanh(r)) # |2 tanh sech²|<=.77
    raise ValueError

def path(tag,amp,R,L,c,law,off,seed):
    delta=c/np.sqrt(d)
    h=np.sqrt((8./3)*delta) if c else 1.e-6
    B=2*delta/h+.75*h+L*h*h/6
    b=.75*h-L*h*h/6
    E=delta/R+L*R*R/6
    g=u*amp
    X=[];Y=[]
    def f(x):return curved(A@x,tag)-g@x
    def read(x):
        i=len(X)
        assert i<k
        val=f(x)+delta*off
        if law=='exact':e=0.
        elif law=='box':e=rng.uniform(-1,1)
        elif law=='amplify':e=np.sign(-g@x)
        elif law=='dampen':e=np.sign(g@x)
        elif law=='mask':e=np.clip((g@x)/delta,-1.,1.)
        elif law=='polar':e=1.-2*(i%2)
        elif law=='history':
            e=np.sign((Y[-1] if Y else 0.)-val+.4*(x@u))
        elif law=='fool':
            if i>=62:e=1.-2*(i%2)
            else:e=np.sign(.12*(x@A[0])+g@x)
        elif law=='hide':
            if i>=62:e=-1.+2*(i%2)
            else:e=-np.sign((Y[-1] if Y else 0.)+.07*(x@u))
        else:raise ValueError
        assert abs(e)<=1
        X.append(x.copy());Y.append(val+delta*e)
        return Y[-1]
    a=renew.solve(read,d,c,R=R,L=L,seed=seed)
    X=np.array(X)
    assert len(Y)==a.calls==k
    radii=np.linalg.norm(X,axis=1)
    assert np.max(radii)<=1. and radii.min()>0
    assert np.linalg.norm(a.x)<=1.
    assert np.allclose(radii[-2:],h,atol=0,rtol=1.e-14)
    # Independent reconstruction of the first threshold crossing and rank.
    m=31
    for q in [5,9,13,17,21,25]:
        slopes=(np.array(Y[:2*q:2])-Y[1:2*q:2])/(2*R)
        if np.linalg.norm(slopes)>=1.16*B+np.sqrt(q+1.)*E:
            m=q; break
    assert m==a.first_pairs
    assert np.max(abs(X[:2*m:2]+X[1:2*m:2]))==0
    r=np.linalg.matrix_rank(X/radii[:,None],tol=1.e-11)
    assert r==a.rank==(59-m if m<31 else 31)
    if m<31:
        block=X[2*m:-4]
        assert np.linalg.norm(block.mean(axis=0))<=1e-14
        assert np.allclose(radii[2*m:-4],.18,atol=0,rtol=1.e-14)
        assert np.allclose(radii[-4:-2],R,atol=0,rtol=1.e-14)
        assert np.linalg.norm(X[-4]+X[-3])==0.
    v=X[-1]/h
    assert np.linalg.norm(X[-2]+X[-1])==0
    q=g@v
    t=np.linalg.norm(a.x)
    m0=a.margin
    assert np.linalg.norm(a.x-v*t)<1.e-13
    assert t==0. or q>=m0-2.e-13
    if amp==0:assert np.array_equal(a.x,np.zeros(d))
    actual=-f(a.x)
    assert actual>=0. and a.guaranteed>=0. and actual>=a.guaranteed-1.e-14
    # Test the pathwise lemma only where its assumptions hold. Count
    # counterexamples to applying it indiscriminately on high odd residuals.
    mismatch=False
    scored=c==.02 and (tag in ('edges','grid','hard') or (tag=='sin' and L==.25))
    if c==.02:
        if m<31:
            lower=1.16*B
        else:
            pg=X[:62:2]@g/R
            lower=np.sqrt(max(0.,pg@pg-31*E**2))
        mismatch=(q<lower-2.e-13 and lower>0.)
        y=min(.16*B,max(0.,lower-B))
        if scored:
            assert not mismatch
            assert actual>=y*(B-y)-1.e-13
    return (r,float(np.max(radii)),actual-a.guaranteed,actual,t,t>m0/2+1.e-14,
            scored,mismatch,abs(q),a.guaranteed)

def solve_panel():
    print('sha256 renew',hashlib.sha256(pathlib.Path(renew.__file__).read_bytes()).hexdigest())
    ranks=collections.Counter()
    allrows=[]
    for tag in ['edges','grid','hard','sin','hinge','tanh']:
        rows=[]
        for amp in [0.,1.e-10,.08,.18,.235,.255,.295,.35,.44,.95]+([2.99] if tag=='hard' else []):
            for R,L in [(1.,0.),(.28,.25)]:
                for law in ['exact','box','amplify','dampen','mask','polar','history','fool','hide']:
                    c=0. if law=='exact' else .02
                    for off in ([0.] if c==0 else [-1.,0.,1.]):
                        seed=int(rng.integers(2**63))
                        row=path(tag,amp,R,L,c,law,off,seed)
                        rows.append(row);ranks[row[0]]+=1
        allrows+=rows
        x=np.array(rows)
        print(tag,'solves',len(x),'moves',sum(x[:,4]>0),'long steps',int(x[:,5].sum()),
              'scored paths',int(x[:,6].sum()),'outside-class directional failures',int(x[:,7].sum()),
              'minimum active safety slack',x[x[:,4]>0,2].min(),flush=True)
    x=np.array(allrows)
    print('ranks',sorted(ranks.items()),'max query norm',x[:,1].max(),'max output norm',x[:,4].max())
    print('paths',len(x),'reads',k*len(x),'min active gain',x[x[:,4]>0,3].min(),
          'max certificate',x[:,9].max(),'regressions',int((x[:,3]<0.).sum()))
    assert set(ranks)=={31,34,38,42,46,50,54}

def sharp_line():
    # Tight worst-case curvature switch at s=t/(2-t/h) for a prescribed
    # margin. Along the negative ray let curvature equal 4 everywhere,
    # along the positive ray 4 up to s then 1. Extend with orthogonal I.
    # Pick q so the reported m matches the target with errors +delta,-delta.
    delta=.02/np.sqrt(d);h=np.sqrt(8*delta/3)
    b=.75*h
    margins=b*np.linspace(.0001,1.,20000)
    t=np.minimum(margins,(margins+b)/4.)
    sw=t/(2.-t/h)
    q=margins+1.5*sw*(1.-sw/(2*h))
    ym=q*h+2*h*h+delta
    yp=-q*h+.5*h*h+3*sw*(h-sw/2)-delta
    length,m,cert=renew.step(ym,yp,h,delta,b)
    gain=q*length-.5*length**2-3*sw*(length-sw/2)
    assert np.allclose(m,margins,rtol=0.,atol=1.e-15)
    assert np.allclose(length,t,rtol=0.,atol=1.e-15)
    assert np.min(gain-cert)>-1.e-17
    ratio=(m*length-gain)/length**2
    assert abs(ratio.max()-25/26)<1.e-12
    print('sharp-line cases',len(q),'max coefficient needed',ratio.max(),
          'endpoint safety slack',gain[-1]-cert[-1])

def quad_check():
    a=31/2.;z=(d-31)/2.
    delta=.02/np.sqrt(d);h=np.sqrt(8*delta/3)
    for R,L,minimum in [(1.,0.,.0279),(.28,.25,.0102)]:
        B=2*delta/h+.75*h+L*h*h/6
        E=delta/R+L*R*R/6
        p0=(B**2+31*E**2)/(2*D)
        p1=((1.16*B)**2+31*E**2)/(2*D)
        def integrand(p):
            pdf=np.exp((a-1)*np.log(p)+(z-1)*np.log1p(-p)-betaln(a,z))
            y=min(.16*B,max(0.,np.sqrt(max(0.,2*D*p-31*E**2))-B))
            return y*(B-y)*pdf/D
        ans,err=quad(integrand,0.,1.,points=[p0,p1],epsabs=1.e-13,epsrel=1.e-13)
        print('quadrature R',R,'L',L,'fraction',ans,'numerical error estimate',err)
        assert ans-err>minimum

if __name__=='__main__':
    quad_check()
    sharp_line()
    solve_panel()
