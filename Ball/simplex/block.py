"""Use the last equal-radius orthogonal block plus the free zero report.
Member i was queried at z+h a_i with a_i orthonormal and a_i.T z = 0.
Any returned weights w represent sum_i w_i (z+h a_i). No new calls.
"""
import numpy as np

def weights(y,h,a=1.,t=1.):
    y=np.asarray(y)
    b=y.shape[-1]
    return (np.asarray(a)[...,None]/b -
             np.asarray(t)[...,None]*(y-y.mean(axis=-1,keepdims=True))/(4*h*h))

def upper(y,h,z2,delta,w):
    """Explicit rank-2 upper on the worst change. Vectorized over leading axes."""
    y=np.asarray(y)
    b=y.shape[-1]
    h2=h*h
    r2=h2*(1-1/b)
    u=z2+h2/b
    a=w.sum(axis=-1)
    v=h2*np.sum((w-a[...,None]/b)**2,axis=-1)
    L=np.sum(abs(w),axis=-1)
    tr=a*(a-1)*u+v
    det=(a-1)*u*v
    nuc=np.sqrt(tr**2+4*np.maximum(-det,0.))
    err=delta*(L+abs(a))
    data=np.sum(w*y,axis=-1)
    bound=data+err+1.25*(tr-a*r2)+.75*(nuc+r2*L)
    cushion=1.e-11*(np.sum(abs(w*y),axis=-1)+err+abs(tr)+nuc+r2*L)
    return bound+cushion,a*a*u+v

def best_centered(y,h,delta):
    """Minimize the explicit rank-2 bound with sum w=1 by soft thresholding."""
    y=np.asarray(y)
    b=y.shape[-1]
    e=delta+.75*h*h*(1-1/b)
    lo=y.min(axis=-1)-e
    hi=y.max(axis=-1)+e+4*h*h/b
    def soft(nu):
        d=nu[...,None]-y
        return np.sign(d)*np.maximum(0.,abs(d)-e)/(4*h*h)
    for _ in range(52):
        nu=(lo+hi)/2
        small=soft(nu).sum(axis=-1)<1
        lo=np.where(small,nu,lo)
        hi=np.where(small,hi,nu)
    w=soft((lo+hi)/2)
    return w+(1-w.sum(axis=-1,keepdims=True))/b

def _choose(y,h,z2,delta,a=1.,t=1.,radius=.99):
    """Keep proposal if legal and safe, else try the best centered certificate.
    If the latter is safe, take the last certified point up to the proposal.
    A zero result with upper 0 means no move was certified by this routine.
    """
    y=np.asarray(y)
    w=weights(y,h,a,t)
    val,n2=upper(y,h,z2,delta,w)
    ok=(val<0.) & (n2<=radius**2)
    if np.all(ok):return w,val
    b=best_centered(y,h,delta)
    v,m=upper(y,h,z2,delta,b)
    good=(v<0.) & (m<=radius**2)
    b=np.where(good[...,None],b,0.)
    lo=np.zeros_like(val)
    hi=np.ones_like(val)
    for _ in range(30):
        u=(lo+hi)/2
        t0=b+(w-b)*u[...,None]
        q,l=upper(y,h,z2,delta,t0)
        good=(q<0.) & (l<=radius**2)
        lo=np.where(good,u,lo)
        hi=np.where(good,hi,u)
    bb=b+(w-b)*lo[...,None]
    ww=np.where(ok[...,None],w,bb)
    v,l=upper(y,h,z2,delta,ww)
    good=(v<0.) & (l<=radius**2)
    return np.where(good[...,None],ww,0.),np.where(good,v,0.)

def choose(y,h,z2,delta,a=1.,t=1.,radius=.99):
    """Use strong convexity to retain at least .00495 times squared step norm in margin."""
    w,v=_choose(y,h,z2,delta,a,t,radius)
    n2=z2*w.sum(axis=-1)**2+h*h*np.sum(w*w,axis=-1)
    scale=np.where(v>-.005*n2,.99,1.)
    return scale[...,None]*w,scale*v-.5*scale*(1-scale)*n2

def solve_late(read,d=2048,*,seed=None,radius=.99):
    """Full solver using only its last block if the original rule rejects."""
    from recover import solve_noise, PLANS
    k=d//2
    m=PLANS[d][0][-1]
    i=0
    A=np.empty((d,m))
    y=np.empty(m)
    def remember(x):
        nonlocal i
        v=read(x)
        j=i-(k-m)
        if j>=0:A[:,j]=x;y[j]=v
        i+=1
        return v
    sol=solve_noise(remember,d,seed=seed,guard=True)
    if not sol.rejected:return sol,None
    from noise import plan
    _,_,_,c,_,schedule=plan(d)
    _,beta,t=schedule[-1]
    z=sol.anchors[-2]
    w,ub=choose(y,float(t)*np.sqrt(float(c)),z@z,float(c)/np.sqrt(d),
                t=float(beta),radius=radius)
    return sol._replace(x=A@w),ub
