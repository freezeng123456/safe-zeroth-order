"""Rational lower bound for the normalized gain, with exact beta tails."""
from math import isqrt, comb
from fractions import Fraction as Q

def upper_root(x):
    scale = 10**16
    t = isqrt(x.numerator*scale**2//x.denominator)
    assert Q(t,scale)**2 <= x < Q(t+1,scale)**2
    return Q(t+1,scale)

D, a, r = map(Q, ('.02592','.015','.95'))
n, d = 30, 128
assert a*a+r*r<=1
delta = upper_root(Q('.02')**2/d)
B2 = 6*delta
s = 2*D
assert 0<B2<Q(49,36)*B2<s
# Beta(a,b) survival function by integration of its polynomial density.
def tail(alpha, beta, x):
    k = alpha+beta-1
    return sum(comb(k,j)*x**j*(1-x)**(k-j) for j in range(alpha))

def positive(t):
    x = t/s
    return s*Q(15,64)*tail(16,49,x) - t*tail(15,49,x)

# phi is decreasing in B², so use the upper bound for both thresholds.
clean = Q(5,13)*positive(B2) - (Q(5,13)-Q(1,8))*positive(Q(49,36)*B2)
cross = Q(3,2)*a*upper_root(Q(1,d-1))
loss = n*(cross+delta/r)**2
cert = clean-Q(5,13)*loss
print('clean gain lower',float(clean))
print('pilot squared error upper',float(loss))
print('expected decrease lower at ceiling',float(cert))
print('worst final gap upper',float(D-cert))
print('certified % lower',float(100*cert/D))
assert cert/D>Q('.0196')
