"""Exact rational constants in shell.md. No packages needed."""
from fractions import Fraction as Q

k, A, L = Q('.75'), Q('1.10'), Q('.38')
B = Q('.8') * A * L
z = Q('.43')
assert B == Q('.3344')
assert Q('.034')**2 * 128 * Q('.05184')**2 < Q('.02')**2
assert Q('.924')**2 < 1-L*L
assert Q('.6')**2*z*z < Q('.286')**2*(1-z*z)
assert Q('.286')+Q('.8')*L == Q('.590')

# Exact cone through r=.75
rmin = Q('.75')
assert max((1+Q('.590'))*rmin/2, rmin-Q('.25')) < Q('.60')
assert rmin*L == Q('.285')
slope = Q('.4')*(Q('.924')-Q('.286'))-Q('.68')*L
assert -Q('.2') + rmin*min(0,slope) >= -Q('.285')
for m in (0, Q('.6')):
    assert A*A*(m*m+Q('.285')**2) < (B+k*m)**2

# Large-radius interval
b0 = B/(A-k)
r0, r1 = b0+k/3, b0+A/3
rjoin = Q('1.035')
assert rmin-Q('.2') >= A/3
assert Q('.8')*k*rmin > Q('.2')*A
assert Q('.2')*k == Q('.15')
assert Q('.2')*L == Q('.076')
assert k/3-Q('.076') == Q('.174')
assert 2*k/3-Q('.076') == Q('.424')
cost = Q('.15')*L + Q('.02')*A/rmin
assert k*k/6 > cost
assert k*k/3 - cost > Q('.101')
assert k*(A-k)/3 == Q('.0875')
assert rmin < rjoin < r0 < r1
assert Q('.424')-Q('.410')*rjoin < 0
assert Q('.590')*r1+Q('.174') < b0
assert A-k == Q('.35')
assert (A-k)*(rjoin-k/3)-B < 0

# Downward rounding of sqrt(1-L^2) gives upward rounding of width.
root = Q('.924986')
assert root**2 < 1-L*L
for r in (rmin, rjoin, r0):
    V = k*(1-root)*r
    W = 0
    if r <= rjoin:
        W = max(0,k*(Q('.424')-Q('.410')*r)+max(0,Q('.35')*r-B))**2/Q('.404')
    assert V+W < Q('.068')
    print(f'r={float(r):.9f}   upper width={float(V+W):.10f}')
print('shell certified for |z|<=.43, |t|<=.38')
