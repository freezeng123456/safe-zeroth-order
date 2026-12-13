import numpy as np
from scipy.special import roots_jacobi
from itertools import product
def nodes(n,a,b):
    r,w=roots_jacobi(n,b,a)
    return r,w/w.sum()
C=3.123
def phia(t):return 1.5*(np.maximum(0.,t-.233)**2-np.maximum(0.,t-.233-1/6)**2)
def phib(t):return 1.5*np.maximum(0.,t-.541)**2
def gap(t):return phia(t)-phib(t)
def clip(z):return np.clip(z,0.,1.)
def test(S=.92,g=.18,tau=.25,lam=.18,a=.2,b=.2,n=28,nd=5,noise=.02079,qs=None,out=False):
    x,wm=nodes(n,30.5,31.5)
    y,wz=nodes(n,31,31)
    m=np.sqrt(.5+.5*x[:,None,None,None])
    z=np.sqrt(1-m*m)*y[None,:,None,None]
    if qs is None:qs=np.r_[0.,.025,.05,.1,.15,.25,.4,.5,.65,.75,.825,.875,.9,.925,.95,.975,1.]
    q=qs[None,None,None]
    d=np.linspace(-noise,noise,nd)[None,None,:,None]
    Z=noise**2-d*d
    l=np.sqrt(m*m-Z)
    T=l+d
    t=S*l+g*z
    G=np.maximum(.04,gap(S*T))
    def evalerror(err):
        x=phia(S*T)-phia(t)+q*gap(t)+1.5*(t-S*T)+err
        w=x/G
        f=clip((w-a)/(1-a-b))
        s=T*(1+(C-1)*f)/(1+3*T*T*f)
        v=lam/g*(x-G*clip((w-tau)/(1-2*tau)))
        v=np.clip(v,-.10,.10)
        assert np.max(s*s+v*v)<=1.
        aa=.5*(Z+(s-l)**2)+1.5*np.maximum(0.,.233+1/6-s*l-z*v)**2-z*v
        J=1+3*l*l
        bb=.5*(Z*(C/J)**2+J*(s-C*l/J)**2)-(C-3*s*l)*z*v+1.5*(z*v)**2
        loss=(1-q)*aa+q*bb+.5*v*v-2*(1-C/4)**2*q*(1-q)/(1+3*q)
        return loss
    hi=np.maximum.reduce([evalerror(k*.00354) for k in (-1,0,1)])
    score=(hi*wz[None,:,None,None]).sum(axis=1).max(axis=1)
    result=(score*wm[:,None]).sum(axis=0)-qs*(65/256-.253746)
    if out:print('excess',np.round(result*1000,3))
    return np.max(result)*1000,qs[np.argmax(result)],result[0]*1000,result[-1]*1000
if __name__=='__main__':
    print(test(out=True))
    for g in (.12,.16,.20,.24,.3):
        for lam in (.12,.2,.3):
            print(g,lam,np.round(test(g=g,lam=lam),4))

