"""Rational checks for the tilted target and the conditional separation."""
from fractions import Fraction as Q

D = Q('.02592')
delta2 = Q('.02')**2/128
ratio2 = 4*delta2 / D**2  # (4 delta / (2D))**2

def contrast(p):
    return p*(2-p)/(6*(1-p))

assert contrast(Q('.32871977'))**2 < ratio2 < contrast(Q('.32871978'))**2

def check(m,T,pmin,slope,gain,per_run):
    p = m*m
    A = m/3
    B = A/(1-p)
    L = B*m
    N = A+B+3*L*B
    t = 4*L*B/N
    assert 0 < t < Q(1,2) and 0 < L < 1
    assert 2*m*N*(1-t) >= 3*T*L*(1-L)
    assert m*N >= 3*L*L*T
    assert m*N*t == 4*L*L
    assert m*N-Q(3,2)*(A*A+B*B+L*L) == contrast(p)
    assert 2*D*max(A,B)**2/T**2 < 1
    assert 1-1/T**2 > Q('.000044')
    q2 = p-(1-p)/(Q(4,3)/t**2-1)
    assert q2 > slope**2 and slope > Q('.4')
    # e is a lower bound on the certified slope in normalized units.
    e = gain
    assert contrast(p) > (A+B)*e and (contrast(p)-(A+B)*e)**2 > ratio2*T**4
    assert 0 < e < Q('.2')
    frac = e*(slope-e)/T**2
    assert pmin*frac > Q('.000044')
    assert per_run*frac > Q('.0000073')
    print('cosine',float(m),'scale ratio',float(T),'tilt',float(t),'fraction >',float(frac),
          'sufficient probability',float(pmin),'expected >',float(pmin*frac),
          'per-run probability',float(per_run),'expected >',float(per_run*frac))

T = Q('1.0001')
for row in [('.58','.010','.533','.0085','.0017'),('.59','.0041','.540','.0212','.00067'),
            ('.60','.0026','.546','.0337','.00043'),('.61','.0019','.553','.0462','.00032')]:
    m,pmin,slope,gain,per_run=map(Q,row)
    check(m,T,pmin,slope,gain,per_run)
