"""Rational verification for the frozen 31-pair obstruction, requiring only Python."""
from fractions import Fraction as F
from math import factorial as fact

d, n = 128, 31
D, T = F('.02592'), F('1.0001')
# b^2 = n delta^2 / (2 Delta R^2) with R^2 = delta sqrt(127)/1.5.
b4 = (n*F('.02')*F('1.5')/(2*D))**2/(d*(d-1))
b = F('.375')
assert b**4 < b4 and b4*T**4 < F('.376')**4
q, m, z = F('.447'), F('.6'), F('.9')
# For Q>=m^2, C increases in sqrt(Q), decreases in b, and has a single
# minimum vs t. Test t=0,z at lower b and upper Q, rounding sqrt(q) down.
r = F('.668')
assert r*r <= q
for t in (0,z):
    assert q*(q-m*m)+b*b*(q*t*t-m*m)-2*b*r*t*(q-m*m)<0
# At t>z use the union of 2^31 one-sided caps on S^30.
cap = 2**31*F(fact(30),4**15*fact(15)*fact(14))*(1-z*z)**15/(30*z)
# Gamma(64)/(Gamma(15.5)*Gamma(48.5)) with pi rounded down.
norm = F(4**63*fact(63)*fact(15)*fact(48),fact(30)*fact(96))/F('3.14159')
def tail(x):
    # Log-concavity tangent, using sqrt(x*(1-x))<=1/2.
    return norm*x**14*(1-x)**47/2/(F('47.5')/(1-x)-F('14.5')/x)
bound = tail(q)+cap*tail(m*m)
print('beta(.447), cap(.9), beta(.36), upper probability')
print(*(float(y) for y in [tail(q), cap, tail(m*m), bound]))
assert bound < F('.00038') < F('.00043')
