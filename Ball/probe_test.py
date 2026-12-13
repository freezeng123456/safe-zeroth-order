"""Algebra, budget, error, support and safeguard checks. No performance tuning."""
from probe import *
from offset_test import check
rng=np.random.default_rng(9901207)
def run(d,c,model,method,safe):
    u=frame(d,1,rng)[:,0]*rng.uniform(.01,1)
    delta=c/sqrt(d)
    err0=rng.uniform(-delta,delta)
    calls=[]
    def gap(x):
        if model=='shift':return 2*sum((x-u)**2)
        if model=='quadratic':return np.linspace(.5,2,d)@((x-u)**2)
        z=x-u
        return sum(.5*z*z+1.5*np.maximum(z,0)**2)
    base=gap(np.zeros(d))
    def read(x):
        assert np.linalg.norm(x)<=1+1.e-12
        calls.append(x.copy())
        return gap(x)-base-err0+delta*(1 if x@u>0 else -1)
    z=probe(read,d,c,model=model,method=method,safe=safe,rng=rng)
    assert np.linalg.norm(z)<=1+1.e-12 and len(calls)<=d//2
    if safe or method=='soft':assert gap(z)<=base+1.e-12
    if safe and calls:
        a=calls[-1]
        assert gap(z)<=gap(a)+max(0,4*delta-a@a/2)+1.e-12
    if method=='tilt' and not safe:
        Q=np.stack(calls)
        r,M=tilt(len(Q))
        np.testing.assert_allclose(Q@Q.T,r+(1-r)*np.eye(len(Q)),atol=1.e-12)
        proj=Q.T@np.linalg.solve(Q@Q.T,Q@u)
        assert gap(z)<=2*np.sum((u-proj)**2)+c*c*M/(8*d)+1.e-11

N=0
for d in (2,3,4,5,7,10,16,32,64):
    np.testing.assert_allclose(check(d//2),tilt(d//2),atol=1.e-12)
    for c in (0,.02,.5,1.5,4.,10.):
        for model in ('shift','quadratic','smooth'):
            for safe in (False,True):
                n=d//2-int(safe)
                methods=['auto']
                if n:
                    methods+=list(options(d,c,n,model))
                    if n>=2 and model=='shift':methods.append('soft')
                for method in methods:
                    run(d,c,model,method,safe)
                    N+=1
print(N,'method checks passed')
for d in (4,16,64,256,1024):
    for c in (0,.1,1.,2.,3.):
        h,lam,alpha,tm,D=threshold(d,c)
        b=(lam-c/h)/(1.5*h)
        assert moment(d,b)<=.25*moment(d,b-2)+1.e-14
print('Threshold moment checks passed')
