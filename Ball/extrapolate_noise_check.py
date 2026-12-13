"""Exact constant checks for the uniform growing-block bounds."""
from fractions import Fraction as Q

B = Q(16, 13)
a = Q(3, 8)
x = Q("0.14")
y = Q("0.116")
L = Q("1.6")
h = Q("0.7")
R = Q("0.99")
assert 1 - R**2 == 2 * Q("0.02985") / 3
assert Q(576, 2197) == Q(8, 3) / (Q(8, 3) - Q(1, 2))**3 < Q("0.263")
assert (1 - x) / 2 >= Q(3, 5)**2 * (1 + x)
assert 1 + x <= Q("1.07")**2
assert B**2 * (Q(5, 8) + a * Q("1.07"))**2 < L
assert (1 + x) * B**2 / 2 < Q("0.864") < R**2 - y
assert (2 + 16 * h) / x**2 + 4 * L**2 * h / y**2 < 1210
assert 4 / x**2 < 1260
assert (4 * 8 * h + 2 * 8 * x) / x**2 < 1260
assert (4 * 2 * L**2 * h + 2 * 4 * L * y) / y**2 < 1260
assert 2 * a**2 * B**2 == Q(72, 169) < Q(3, 7)
assert 2**3 < Q(11, 8)**7
print('All uniform dimension and noise constants verified.')
