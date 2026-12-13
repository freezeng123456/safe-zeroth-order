"""Exact rational comparisons, including lower sums for Beta(31/2,97/2)."""
from fractions import Fraction as Q
from math import isqrt, factorial as fac
def sqrtb(x):
    v=10**18
    t=isqrt(x.numerator*v*v//x.denominator)
    return Q(t,v),Q(t+1,v)
D=Q('.02592')
lo,hi=sqrtb(Q('.02')**2/128)
def cone():
    p=Q('.12');a=Q('1.86');q0=Q('.88')
    C=(3-a)/(6*a);alpha=C*q0*q0;A=Q(1,6)-alpha
    l2=p/(1-p)
    assert A>0 and l2*q0*q0<4*A*A*a*a
    assert l2*9>q0**2*(3-a)**2
    T=l2/(4*a*a*C);d0=l2/(2*a)
    assert T-d0+Q(1,6)>0
    B=d0+(T+alpha-2*d0)**2/(4*(T-d0+Q(1,6)))
    assert 2*D*(A+B)<4*lo and D*abs(A-B)/2<lo
    cap=128*Q(4**63*fac(63)**2,fac(126))*Q(1,127)*Q(100000,314159)*(1-p)**63*sqrtb((1-p)/p)[1]
    assert cap<Q('.00391')
    print('fixed',float(A),float(B),'range',float(2*D*(A+B)),'cap',float(cap))

# A common integer lower density at each endpoint, with mesh 1/N.
# kappa*p^(14+1/2)*(1-p)^(47+1/2).
N=10000;prec=10**14
norm=Q(4**63*fac(63)*fac(15)*fac(48)*100000,314160*fac(30)*fac(96))
unit=norm/(N**63*prec)
def f(j):
    return j**14*(N-j)**47*isqrt(j*(N-j)*prec*prec)
values=[f(j) for j in range(N+1)]
mass=[min(a,b) for a,b in zip(values,values[1:])]
assert Q('.998')<unit*sum(mass)<1
def lower(R,L):
    R,L=Q(R),Q(L)
    assert 0<8*hi/3<=R*R<=1
    Bhi=sqrtb(6*hi)[1]+L*8*hi/18
    Blo=sqrtb(6*lo)[0]+L*8*lo/18
    # Only the event 2D p>B^2 is charged for pilot errors.
    t=Blo**2/(2*D)
    prob=1-unit*sum(mass[:int(N*t)])
    A=31*(hi/R*sqrtb(prob)[1]+L*R**2/(2*sqrtb(Q(127))[0]))**2
    slope=2*D/N
    cap=Q(5,4)*6*lo
    i0=int(Bhi**2/slope)+1
    i1=int((Bhi**2+cap)/slope)+1
    g=unit*(slope*sum(i*mass[i] for i in range(i0,i1))-Bhi**2*sum(mass[i0:i1])+cap*sum(mass[i1:]))
    bound=(g-A)/(5*D)
    print('R,L',float(R),float(L),'clean %',float(20*g/D),'pilot %',float(20*A/D),'certified %',float(100*bound))
    return bound
def chance(R,frac):
    R,frac=Q(R),Q(frac)
    p=(6*hi+5*frac*D+31*(hi/R)**2)/(2*D)
    assert 0<=frac*D<6*lo/4
    prob=unit*sum(mass[int(N*p)+1:])
    print('R',R,'saving >',100*frac,'percent chance >',float(prob))
    return prob
if __name__=='__main__':
    cone()
    print('beta total lower',float(unit*sum(mass)))
    for R,L in [('1','0'),('.43','0'),('.43','.25'),('.34','0'),('.34','.25'),('.34','.5')]:
        print('margin %',float(100*lower(R,L)-Q('.391')))
    for R in ['1','.34']:
        for x in ['0','.01','.03']:chance(R,x)

