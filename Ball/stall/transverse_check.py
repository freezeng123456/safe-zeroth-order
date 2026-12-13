"""Exact rational inequalities for transverse.md."""
from fractions import Fraction as Q
from math import comb, factorial

D = Q(".00648")
g2 = 2 * D
M = Q(3, 2)
e = Q(".00176775")
assert e**2 < Q(".02")**2 / 128 and 0 < g2 < 1


def slope2(c):
    return g2 * c**2 / (1 - c**2)


def cap(c, sqrt_upper):
    # One-sided upper bound, using pi > 3.
    v = 1 - c**2
    assert 0 < v < sqrt_upper**2
    density = Q(4**63 * factorial(63)**2, 3 * factorial(126))
    return density * v**63 * sqrt_upper / (127 * c)


c0, c1, c2 = map(Q, [".53886", ".56145", ".64597"])
assert slope2(c0) < 2 * M * e
assert slope2(c1) < Q(9, 4) * M * e
assert slope2(c2) < Q(7, 2) * M * e
assert Q(1, 4) + Q(7, 4) == 2
assert Q(7, 4) + Q(5, 4)**2 / 7 < 2

chord = 2 * comb(65, 2) * cap(c0, Q(".843"))
origin = 64 * cap(c1, Q(".83"))
planes = comb(65, 3) * (1 - c2**2)**63
failure = origin + planes
assert chord < Q("1e-7")
assert failure < Q("2.26e-10")
assert D * failure < Q("1.464e-12")
print("chord-only upper", float(chord))
print("origin upper", float(origin), "planes upper", float(planes))
print("movement upper", float(failure), "absolute saving upper", float(D * failure))
