"""Rational upper certificate for orthogonal signed-pair pilots (no packages)."""
from fractions import Fraction as Q
from math import comb,isqrt
D=Q('.02592')
k=Q('.75')
delta2=Q('.02')**2/128
C2=36*delta2/((2*D)**2*k**4)
assert 0<C2<1
assert (Q('.6')**2)*(1+k*k)==Q('.75')**2
scale=10**7

def numerator(t,n,a,b):
    """Survival of Beta(a,b) at t/n times n**(a+b-1)."""
    j=a+b-1
    return sum(comb(j,i)*t**i*(n-t)**(j-i) for i in range(a))
def tail(p,a,b):
    return Q(numerator(p.numerator,p.denominator,a,b),p.denominator**(a+b-1))
def cap(j):
    """Upper coordinate tail at j/scale, unit sphere in 127 dimensions."""
    return Q(numerator(scale+j,2*scale,63,63),(2*scale)**125)
def sqrt_down(a):
    return isqrt(scale*scale*a.numerator//a.denominator)

def bad():
    x=sqrt_down(C2/(1+C2))
    hit=tail(Q('.36'),16,48)
    coord=2*cap(x)
    value=31*coord*hit
    print('p>=.36',float(hit),'coordinate',float(coord),'bad upper',float(value))
    assert value<Q('.000066')
    return value

def ideal(N=4096):
    # Conditional success increases with directional overlap. For p above
    # (3/4)^2 bound by one, elsewhere take right endpoints in p.
    assert N%16==0
    den=(2*scale)**125
    t0=N**63
    total=0
    for i in range(1,9*N//16+1):
        t1=numerator(i,N,16,48)
        assert 0<=t1<=t0
        root_p=isqrt(i*scale**2//N)+1
        root_1mp=isqrt((N-i)*scale**2//N)+1
        j=max(0,scale*(3*scale-4*root_p)//(3*root_1mp))
        assert j<=scale
        total+=(t0-t1)*numerator(j+scale,2*scale,63,63)
        t0=t1
    ans=Q(total+t0*den,N**63*den)
    print('ideal upper',float(ans),'mesh',N)
    assert ans<Q('.000330')
    return ans
if __name__=='__main__':
    val=bad()+ideal()
    print('failure of uniform target, success <',float(val))
    assert val<Q('.000396')<Q('.00043')

