"""Explore convex piecewise-affine responses. Optimize surrogate quadrature only."""
import sys
sys.path.insert(0,"..")
from lab import *
from scipy.optimize import minimize
def design(S=.96,g=.17,noise=.02079,radial=None,delta=.00354,n=24,nz=24,nq=21,nd=3,step=.10,smooth=None,init=None,iters=90,fit=True):
    # (m,d,z,q,err), use exact hinge loss in training
    x,wm=nodes(n,30.5,31.5)
    mask=wm>1e-5
    x,wm=x[mask],wm[mask]
    y,wz=nodes(nz,31,31)
    m=np.sqrt(.5+.5*x[:,None,None,None,None])
    z=np.sqrt(1-m*m)*y[None,None,:,None,None]
    qs=np.linspace(0,1,nq)
    q=qs[None,None,None,:,None]
    eps=np.array([-1,1])[None,None,None,None,:]*delta
    if radial is None:radial=noise
    d=np.linspace(-radial,radial,nd)[None,:,None,None,None]
    Z=noise**2-d*d
    l=np.sqrt(m*m-Z)
    T=l+d
    t=S*l+g*z
    G=np.maximum(.04,gap(S*T))
    v=phia(S*T)-phia(t)+q*gap(t)+1.5*(t-S*T)+eps
    w=v/G
    shape=w.shape
    knots=np.arange(-.5,1.5001,step)
    L=len(knots)
    r=np.clip((w+.5)/step,0,L-1)
    i=np.clip(r.astype(int),0,L-2)
    a=r-i
    sA=T*np.maximum(1,2.199/(1+3*T*T))
    sB=T*np.minimum(1.5,C/(1+3*T*T))
    # piecewise linear s(q), correction tabulated at .70 and below/above
    V=np.clip((T-.70)/.07,-1.,1.)
    coeff=np.stack([np.maximum(-V,0),1-np.abs(V),np.maximum(V,0)])
    def basis_gradient(grad):
        return np.stack([(np.bincount(i.ravel(),weights=(grad*h*(1-a)).ravel(),minlength=L)+np.bincount((i+1).ravel(),weights=(grad*h*a).ravel(),minlength=L)) for h in coeff])
    def calc(u):
        b=(u[:,i]*(1-a)[None]+u[:,i+1]*a[None])
        return (coeff*b).sum(axis=0)
    jn=1+(C-1)*q
    X=jn/(1+3*q)
    full=.5*X**2-1.5*X+(1-q)*phia(X)+q*phib(X)
    baseline=.5*(1-m*m)*(1-q)+C*C*(1-m*m)*q/(8*(1+3*m*m))
    fixed=-full-baseline-q*(65/256-.253746)
    def obj(params,report=False):
        f,vv=params.reshape(2,3,L)
        s=sA+(sB-sA)*calc(f)
        b=.2*calc(vv)
        D=(S*S+g*g)/2
        a0=np.minimum(1.,s/S)
        J=1.5*S*T-phia(S*T)+v-.00354
        r=1-np.sqrt(np.maximum(.01,1+.5*a0*(a0*D-J)))
        off=np.maximum(0,s-S)
        limit=a0*g-r+off
        free=b>limit
        b=np.maximum(limit,b)
        t=l*s+z*b
        loss=(fixed+.5*(s*s+b*b)-1.5*t+(1-q)*phia(t)+q*phib(t))*1000
        worst=np.max(loss,axis=-1)
        wt=(loss>=worst[...,None]) # duplicates negligible
        pr=(worst*wz[None,None,:,None]).sum(axis=2)
        if report:
            score=(pr.max(axis=1)*wm[:,None]).sum(axis=0)
            return score
        def softmax(x,axis,scale):
            M=x.max(axis=axis,keepdims=True)
            e=np.exp((x-M)/scale)
            tot=e.sum(axis=axis,keepdims=True)
            return (M+scale*np.log(tot)).squeeze(axis),e/tot
        ad,dr=softmax(pr,1,sm)
        total,qr=softmax((ad*wm[:,None]).sum(axis=0)+.55*(4*qs*(1-qs))**2,0,sm)
        wgt=wt*(wz[None,None,:,None,None]*wm[:,None,None,None,None]*dr[:,:,None,:,None]*qr[None,None,None,:,None])
        sl=-1.5+3*((1-q)*np.clip(t-.233,0,1/6)+q*np.maximum(t-.541,0))
        deriv=np.where(s>S,1.,(g+.25*(2*a0*D-J)/(1-r))/S)
        gs=basis_gradient(1000*wgt*(s+l*sl+np.where(free,0.,(b+z*sl)*deriv))*(sB-sA))
        gb=basis_gradient(200*wgt*free*(b+z*sl))
        grad=np.stack([gs,gb]).ravel()
        return total,grad
    if init is None:
        f=clip((knots-.2)/.7)
        b=.8*(knots-clip((knots-.22)/.56))
        init=np.repeat(np.stack([f,b])[:,None],3,axis=1).ravel()
    if fit:
        for sm in (smooth or [.10,.025,.006]):
            ans=minimize(obj,init,method='L-BFGS-B',jac=True,bounds=[(0.,1.)]*(3*L)+[(-.49,.49)]*(3*L),options={'maxiter':iters,'maxcor':15})
            init=ans.x
    return obj(init,True),init.reshape(2,3,L)

