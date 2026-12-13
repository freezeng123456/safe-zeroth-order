"""Rational inner-region width for the raw-pair obstruction. No packages."""
from fractions import Fraction as Q
from math import isqrt
def lower(x):
    n=10**9
    return Q(isqrt(n*n*x.numerator//x.denominator),n)
ranges=[('.12','.376'),('.19','.366'),('.25','.35'),('.34','.325'),('.42','.30')]
limit=Q('.068')
D=Q('.02592')
assert (limit*D)**2<Q('.02')**2/128
for Z,T in ranges:
    Z,T=Q(Z),Q(T)
    U=lower(1-T*T)
    zmax=Z/lower(1-Z*Z)
    g=Q('.6')*zmax
    beta=g+Q('.8')*T
    assert 0<T/U<Q('.8') and beta<U
    A=Q('.15')*T/(U-g)
    B=Q(9,16)*(1-U)+Q(3,4)*max(0,Q('.5')-Q('.75')*(U-beta))**2
    assert A<Q('.06741') and B<Q('.04831')
    assert max(A,B)<limit
    print('Z',Z,'T',T,'uncapped width <=',float(A),'edge width <=',float(B))

