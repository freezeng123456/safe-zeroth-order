"""Diagnose quiet first blocks. Preserve original test cases."""
import numpy as np
from recover import solve_noise,PLANS
from pathlib import Path

def produce(d,radius,seed,noisy):
    u=np.sin(np.arange(d)+1.)
    u*=radius/np.linalg.norm(u)
    lam=np.linspace(1.,4.,d) if radius else np.full(d,4.)
    def gap(x):
        v=x-u
        return .5*(lam@(v*v)+(4-lam)@np.maximum(v,0.)**2)
    start=gap(0.)
    delta0=float(PLANS[d][1])/np.sqrt(d)
    delta=delta0 if noisy else 0.
    A=[];y=[]
    def read(x):
        sign=1 if u@x>=0 else -1
        val=gap(x)-start+(1+sign)*delta
        A.append(x)
        y.append(val)
        return val
    result=solve_noise(read,d,seed=seed,guard=True)
    assert result.rejected
    return np.array(A).T,np.array(y),delta0,result,gap

def stationary(A,y,delta,p,report=True):
    n=len(y)
    r=np.linalg.norm(A[:,0])
    # A^T A = B^2. Get a diagonal H in the un-tilted basis.
    a=np.sqrt(n*(1-p)/(n-1))
    z=np.sqrt(n*p)
    b=(z-a)/n
    B=a*np.eye(n)+b
    assert np.max(abs(A.T@A/r**2-B@B))<5e-11
    # stationarity region 2*(y - offset +/- delta) /r²
    center=2*y/r**2
    width=2*delta/r**2
    for e in [0.,-1.,1.]:
        vals=center-e*width
        tgt=np.maximum(vals-.95*width,np.minimum(vals+.95*width,2.5))
        h=np.linalg.solve(B*B,tgt)
        margin=min(h.min()-1,4-h.max())
        if report:print('origin/δ, width, target range, H range, margin',e,width,tgt.min(),tgt.max(),h.min(),h.max(),margin)
        if margin>0:
            assert abs((B*B)@h-vals).max()<width
            return True
    return False

def diagnostic(d,radius,seed,noisy):
    A,y,delta,result,gap=produce(d,radius,seed,noisy)
    p=float(PLANS[d][3]);blocks=PLANS[d][0]
    print('d',d,'start',gap(0.),'unguarded',gap(result.anchors[-1]),'delta',delta)
    print('stationary construction',stationary(A[:,:blocks[0]],y[:blocks[0]],delta,p))
    r2=(A*A).sum(axis=0)
    shift=y-1.25*r2
    print('block size, min, max, most negative value / delta, |score| - stationarity threshold in delta')
    i=0
    for n in blocks:
        s=slice(i,i+n)
        print(n,(y[s]/r2[s]).min(),(y[s]/r2[s]).max(),y[s].min()/delta,((abs(shift[s])-.75*r2[s])/delta).max()-2)
        i+=n
    print('best pair margin in δ')
    best=(-np.inf,None)
    for i in range(0,len(y),256):
        s=slice(i,i+256)
        pos=np.maximum(0,A[:,s].T@A)
        m=(abs(shift[s,None]-shift)-.75*np.sqrt(np.maximum(0,(r2[s,None]+r2)**2-4*pos**2)))/delta-2
        j,k=np.unravel_index(m.argmax(),m.shape)
        if m.max()>best[0]: best=(m.max(),(i+j,k))
    print(best)
if __name__=='__main__':
    diagnostic(2048,.006,109,True)
    diagnostic(4096,.01,110,True)
