"""Algebra and query-trace checks for batch.md and feedback.md."""
from fractions import Fraction as F
import numpy as np
from math import sqrt
from split import fixed,feedback

l=F(39,80); eps=F(1,80); t=F('.19638'); b=F('1.2005')
rho=eps/(1-l); a=eps/(1+F(3,4)*rho)
C=F(4,3)*t*(2-t)
A=1+l*(b*b-2*b)-a
B=l*b*(1+t-b)+a*t
D=-C+l*(b*b-2*b*t)-a*t*t
assert 2*A==F(27779296913,26720000000)
assert B==F(-368439,668000000000) and D==F(-283170249,33400000000000)
assert l<F('.86')**2<1-4*rho
J=max(abs(b-1),abs(b-1-F(3,4)*(b-t)))
c=F(1,10**7)
E1sq=b*b*6*l*c/16
E2sq=6*rho*c/16
cross=F('.00013')
assert cross**2>=4*E1sq*l*J**2
assert 2*(A+cross+E1sq+E2sq)<F('1.04')
print('Exact 2A, B, D',2*A,B,D)
print('Upper with c at most 1e-7 strictly below 1.04')
for z in (F(1,20),F(1,10),F(1,5),F(3,10),F(39,100)):
    C=F(4,3)*z*(2-z)
    s=C/(1-z*z)
    g=1+z
    bp=z*z/(2*s*(1-z+z*z))
    tp=bp-z/(s*g)
    Ap=-(g*g-2*g)+2*s*(g-1)*bp-1
    Bp=s*g*(tp-bp)+z
    Dp=-F(8,3)*(1-z)*tp-(g*g-2*g*z)+2*s*((g-z)*bp-g*tp)-z*z
    assert Ap==-z*z*(1-z)**2/(1-z+z*z)<0 and Bp==Dp==0
    # squared parameters remove all radicals from lower-bound identities
    H2=1-z+z*z
    A2=(1-z)/H2
    b2=z*z*(2-z)/H2
    ratio=1-z*z
    assert s*ratio*(1-z)/(z*(2-z))==F(4,3)*(1-z)
    assert 2*(1-2*s*ratio*A2+s*ratio**2*A2)-F(8,3)*b2*z*z==2*(1-C)
print('Rational spot checks of derivatives and the lower construction passed')
rng=np.random.default_rng(75136)
n=0
for d in [8,15,32,64,160,241]:
    for c in [0,1.e-7,.5]:
        for rule in [fixed,feedback]:
            u=rng.standard_normal(d)
            u/=np.linalg.norm(u)
            calls=[]
            def read(x):
                calls.append(x.copy())
                assert np.linalg.norm(x)<=1+1e-12
                return 2*x@x-4*x@u+c/sqrt(d)*np.sign(x@u)
            out=rule(read,d,c,rng=rng)
            assert np.linalg.norm(out)<=1+1.e-12 and len(calls)==d//2
            if rule==feedback:
                k=max(2,(d+40)//80)
                Q=np.stack(calls[:-k])
                X=np.stack(calls[-k:])
                P=Q-Q.mean(axis=0)
                h=np.linalg.norm(Q[0])
                y=-1.2005*P.T@np.array([2*x@x-4*x@u+c/sqrt(d)*np.sign(x@u) for x in Q])/(4*h*h)
                y*=min(1.,.86/max(1.e-15,np.linalg.norm(y)))
                V=(X-y)/h
                assert np.linalg.norm(P@V.T)<1.e-10
                assert np.linalg.norm(V@V.T-np.eye(k))<1.e-10
            n+=1
print(n,'method-budget traces passed, including fresh orthogonality and feasibility')
