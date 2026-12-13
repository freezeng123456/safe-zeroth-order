"""Robust decrease from function values on a simplex (step.md and step_audit.md).

A has independent probe vectors as columns, based at the supplied origin.
y are paid values minus the zero report. delta is the absolute error per
value, not c. The code uses ordinary floating point, not interval arithmetic.
Charges any measured positive Gram coupling before accepting a move.
"""
import numpy as np
from typing import NamedTuple

class Step(NamedTuple):
    point: np.ndarray
    change_upper: float
    relaxed_lower: float
    dual_minimizer_norm: float
    iterations: int

def nearest_box(y,r,delta):
    """Minimum-norm initial gradient for an orthogonal frame of lengths r."""
    y,r=np.asarray(y),np.asarray(r)
    def at(e):
        return np.maximum(0.,(y-delta-e-2*r*r)/r)+np.minimum(0.,(y+delta-e-.5*r*r)/r)
    lo,hi=-delta,delta
    for _ in range(54 if delta else 0):
        e=(lo+hi)/2
        if np.sum(at(e)/r)>0:lo=e
        else:hi=e
    return at(.5*(lo+hi))

def robust_step(A,y,delta=0.,*,iterations=150,rtol=1.e-6,radius=1.):
    """Primal upper and dual lower. The latter is a compatible quadratic
    guarantee if dual_minimizer_norm<=1. A zero step with a wide bracket
    means the algorithm did not certify descent, not that it is impossible.
    """
    A=np.asarray(A,dtype=float)
    y=np.asarray(y,dtype=float)
    if A.ndim!=2 or y.shape!=(A.shape[1],) or delta<0 or A.shape[0]<len(y) or not len(y):
        raise ValueError("Require independent columns, one reading per column and nonnegative delta")
    if not np.isfinite(A).all() or not np.isfinite(y).all() or not np.isfinite(delta):
        raise ValueError('Require finite inputs')
    if not (0<radius<=1) or iterations<0 or rtol<0:raise ValueError("Check output radius and iteration controls")
    n=len(y)
    Q,B=np.linalg.qr(A,mode='reduced')
    r2=np.sum(B*B,axis=0)
    if np.max(r2)>1+1e-11 or np.linalg.cond(B)>1e7:
        raise ValueError('Require well-conditioned probe columns in the unit ball')
    W=np.linalg.inv(B)
    gram=W@W.T
    off=gram-np.diag(np.diag(gram))
    # trace of the correction in step_audit.md. Index 0 is the origin.
    # We compute squared distances from differences to avoid cancellation.
    D=np.maximum(0.,-gram.sum(axis=1))@r2
    for j in range(1,n):
        pos=np.maximum(0.,off[:j,j])
        if np.any(pos):
            D+=pos@np.sum((B[:,:j]-B[:,j:j+1])**2,axis=0)
    if not np.isfinite(D):raise ValueError('Numerically singular Gram matrix')
    normalized=off/np.sqrt(np.outer(np.diag(gram),np.diag(gram)))
    I=np.eye(n)
    best=np.zeros(n);upper=0.
    scale=np.mean(r2)
    def inspect(x):
        nonlocal best,upper
        x=x/max(1.,np.linalg.norm(x)/radius)
        t=W@x
        Z=np.outer(x,x)-(B*t)@B.T
        terms=np.array([t@y,delta*(abs(t).sum()+abs(t.sum())),1.25*np.trace(Z),
                        .75*(1+D)*np.sum(abs(np.linalg.eigvalsh(Z)))])
        # Conservative margin for cancellation. Not a rigorous roundoff bound.
        val=terms.sum()+1e-11*(scale+abs(t)@(abs(y)+r2)+abs(terms).sum())
        if val<upper:best,upper=x.copy(),val
    # Cheap Taylor component candidate. For orthogonal sites use the shared offset exactly.
    if abs(normalized).max()<=1.e-12:
        inspect(-.25*(B@(nearest_box(y,np.sqrt(r2),delta)/np.sqrt(r2))))
    r=1.25*r2-y
    t=np.sign(r)*np.maximum(0.,abs(r)-.75*r2-2*delta)/r2
    if np.any(t):
        v=B@t
        margin=r@t-(.75*r2+delta)@abs(t)-delta*abs(t.sum())
        if margin>0:inspect(.25*margin*v/(v@v))
    # Geometry-independent Taylor certificate for signed combinations.
    # Use it even when the spectral correction is large.
    if np.any(t) and margin>0:
        step=min(.25*margin/(v@v),radius/np.linalg.norm(v))
        value=-step*margin+2*step**2*(v@v)
        val=value+1.e-11*(scale+step*abs(t)@(abs(y)+2*r2+2*delta))
        if val<upper:best,upper=step*v,val
    # Minimize g^T H^{-1}g/2 over the adversary's Hessian and errors.
    # Scale the error variables to keep the line search well conditioned.
    k0=scale
    k1=scale/np.sqrt(n)
    def dual(H,v,u):
        g=W.T@(y+k0*v-k1*u-.5*np.sum(B*(H@B),axis=0))
        x=-np.linalg.solve(H,g)
        return -.5*g@x,x
    H=2.5*I;v=np.zeros(n);u=0.
    value,x=dual(H,v,u)
    tau=1/scale
    for it in range(iterations+1):
        inspect(x)
        if it==iterations or upper+value<=rtol*max(scale*1.e-12,value):break
        t=W@x
        dH=.5*(np.outer(x,x)-(B*t)@B.T)
        dv=k0*t;du=-k1*t.sum()
        tau*=1.6
        for _ in range(70):
            e,M=np.linalg.eigh(H+tau*dH)
            H1=(M*np.clip(e,1.,4.))@M.T
            v1=np.clip(v+tau*dv,-delta/k0,delta/k0)
            u1=np.clip(u+tau*du,-delta/k1,delta/k1)
            val1,x1=dual(H1,v1,u1)
            descent=(dH*(H1-H)).sum()+dv@(v1-v)+du*(u1-u)
            if val1<=value-.25*descent+1e-15*max(scale,value):
                H,v,u,value,x=H1,v1,u1,val1,x1
                break
            tau*=.5
        else:break
    return Step(Q@best,float(upper),float(-value),float(np.linalg.norm(x)),it)

