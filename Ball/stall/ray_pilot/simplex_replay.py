"""Numerical replay on the proved site regions and on generic safe quadratics.
Run after the exact inequalities. No frequency estimates are used for inference.
"""
import numpy as np
import simplex as alg
rng=np.random.default_rng(84623)
D,g,T,eps=alg.D,alg.GAMMA,alg.T,alg.DELTA

def shell(x):
    # Dimensionless. u=e0, w=e1. Certify the selected maximizer on all three
    # families by maximizing the affine linearization of the dual objective.
    u,w=x[:2]
    Z=.8*u+.6*w
    h=-.6*u+.8*w
    q=np.linalg.norm(x[2:])
    r=np.hypot(h,q)
    k=.75
    A=1.1
    L=.38
    B=.3344
    # Coordinates of the dual point in the (Z,h,T) basis.
    if r>1.33 and abs(h)<=L*r:
        z0=-.6*k
        h0=A*h/r-.8*k
        q0=A*q/r
        cost=B+.2*A*h/r
    else:
        c=np.clip(1.5*(q-w) if -w<=q else -3*w,0,k)
        z0,h0,q0,cost=-.6*c,-.8*c,min(3*q,c),0.
    p=np.array([z0,h0,q0])
    a=np.array([Z,h,q])
    y=a-p/3
    wy=.6*y[0]+.8*y[1]
    t=y[1]-.2
    H=np.hypot(t,y[2])
    sup=H if abs(t)<=L*H else abs(t)*L+abs(y[2])*np.sqrt(1-L*L)
    upper=max(0.,k*(abs(y[2])-wy),A*sup-k*wy-B)
    if abs(upper-(p@y-cost))>1.e-10:
        raise ValueError("outside explicit support cases")
    return x@x/2-u+p@a-p@p/6-cost

def cone(x):
    # The scalar expression is exact at the covered large-radius sites.
    # At small sites the conjugate maximizer always has rho <= 3r here.
    t=x[0]
    r=np.linalg.norm(x[1:])
    z=r+.115*t
    m=1.5/(1+1.035**2)
    M=1.5/(1+.115**2)
    C=1/1.15
    y=.4645/(1+.115*.4645)
    a=m*((1-1.035*.4645)/(1+.115*.4645))**2
    z0=(y+2*M*.115)/(2*(M-a))
    B=(y+2*M*.115)**2/(4*(M-a))-M*.115**2
    split=(C-y)/(2*a)
    if t>=1 and C>3*r:
        raise ValueError("outside explicit support cases")
    val=M*max(z-.115,0.)**2 if z<=z0 else (
        a*z*z+y*z if z<=split else C*z-C*C/(4*m))-B
    return x@x/2-t+val

def check(run,field,seed):
    calls=[]
    def read(x):
        assert np.linalg.norm(x)<=1
        f=run(x)
        j=len(calls)
        err=field(x,j,calls)
        assert abs(err)<=eps
        calls.append((f+err,x.copy()))
        return f+err
    out=alg.solve(read,seed=seed)
    assert len(calls)==out.calls==64
    assert np.linalg.norm(out.output)<=1
    assert abs(np.linalg.norm(out.direction)-1)<1.e-12
    zero=run(np.zeros(128))
    gain=zero-run(out.output)
    assert gain>=-1.e-12
    return out,gain

def field(x,i,past):
    if i>=62:
        return -eps if i==62 else eps
    witness=x[1]+(past[-1][0]-.66 if past else 0.)
    return np.sign(witness)*eps

def main():
    for idx in range(4):
        y=np.array([0.]*idx+[1.]*(62-idx))
        x=alg.recover(y)
        assert abs(x.sum())<1.e-10 and np.max(abs(x))<.38+1.e-12
    n=0
    for seed in range(100):
        A=alg.frame(np.random.default_rng(seed))
        assert np.max(abs(A.T@A-(62*np.eye(62)-1)/61))<1.e-12
        z=.8*A[0]+.6*A[1]
        t=(-.6*A[0]+.8*A[1])/np.sqrt(1-z*z)
        if np.max(np.abs([z,t,A[0]]))>.38:
            continue
        for s in (g,g/T):
            for f in (shell,cone):
                run=lambda x:s*s*f(x/s)+eps
                out,gain=check(run,field,seed)
                if out.direction[0]>=.60:
                    assert gain>.01726*D
                    n+=1
    assert n
    print("restricted replay, certified-angle cases exercised",n)
    n=0
    for seed in range(112,212):
        h=rng.uniform(1,4,128)
        x0=rng.normal(size=128)
        x0/=np.linalg.norm(x0)
        for norm in (0.,1.e-9,.06,.25,1.):
            star=x0*norm
            run=lambda x:(x*h)@(x/2-star)-eps
            out,gain=check(run,field,seed)
            if norm==0:
                assert not np.any(out.output)
            n+=1
    print("safety replays including stationary and boundary",n)
if __name__=="__main__":
    main()
