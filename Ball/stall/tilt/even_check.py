"""Additional bound for arbitrary even curvature, using spherical Poincare."""
from certify import D, Q, n, d, r, a, delta, clean, upper_root
error = n*(Q(3,2)*a*upper_root(Q(1,d-2))+delta/r)**2
gain = clean-Q(5,13)*error
print('general even error upper', float(error))
print('general even gap upper',float(D-gain))
print('general even % lower',float(100*gain/D))
assert gain/D>Q('.0196')
