"""Budget, linear algebra and guardrail tests. No performance sweep."""
from recursive import plan,recursive
import numpy as np
from math import sqrt

def test(d,n,c):
    rng=np.random.default_rng(17*d+n)
    u=rng.normal(size=d);u/=np.linalg.norm(u)
    cfg=plan(d,c,n)
    h=cfg['radius']
    offset=c/sqrt(d)
    calls=[]
    def read(x):
        assert np.linalg.norm(x)<=1+1.e-12
        z=x-u
        val=(z@z/2+1.5*np.maximum(z,0)@np.maximum(z,0)
             -u@u/2-1.5*np.maximum(-u,0)@np.maximum(-u,0))
        val+=offset*(1+np.sign(x@u))
        calls.append((x.copy(),val))
        return val
    X=recursive(read,d,c,blocks=n,rng=rng)
    assert len(calls)==d//2
    past=np.empty((d,0))
    z=np.zeros(d)
    for b,beta in zip(cfg['readings'],cfg['betas']):
        pts,ys=zip(*calls[:b])
        calls=calls[b:]
        V=(np.array(pts).T-z[:,None])/h
        assert np.linalg.norm(past.T@V)<2.e-8
        assert np.linalg.norm(V.T@V-np.eye(b))<2.e-8
        assert np.linalg.norm(z@V)<2.e-8
        y=np.array(ys)
        z=z+beta*(V@(y.mean()-y))/(4*h)
        z=z/max(1.,np.linalg.norm(z)/cfg['cap'])
        past=np.column_stack([past,V-V.mean(axis=1,keepdims=True)])
    np.testing.assert_allclose(z,X,atol=1.e-9,rtol=1.e-9)
    assert len(calls)==0
for d,n in [(8,1),(8,2),(19,3),(63,5),(64,16),(127,8)]:
    for c in (0.,.02):test(d,n,c)
assert plan(262144,1.e-8,2,True)['gap_bound']==1.0321
assert plan(262144,1.e-5,186)['gap_bound']<1.034
print('12 independent trace replays and two analytical plans passed.')
