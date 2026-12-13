"""Rational checks for the stationary cone in cone.md."""
from fractions import Fraction as Q
from math import factorial

D = Q(".00648")
d0 = D / 3
e = Q(".00176775")
assert e**2 < Q(".02")**2 / 128 and 2 * D < 1
assert abs(d0 - 2 * e) < e


def check(a, c, sqrt_upper, movement_limit):
    assert 0 < a < 3 and 0 < c < 1
    v = 1 - c**2
    L2 = 2 * D * c**2 / v
    B = L2 / (2 * a)
    r = a / (3 - a)
    peak = d0 + B + (B * (r - 1))**2 / (4 * (d0 + B * r))
    assert peak < 4 * e
    assert v < sqrt_upper**2
    # Spherical density constant bounded using pi > 3.
    density = Q(4**63 * factorial(63)**2, 3 * factorial(126))
    movement = 64 * density * v**63 * sqrt_upper / (127 * c)
    assert movement < movement_limit
    print("a", float(a), "cap", float(c), "slack", float(4 * e - peak))
    print("  movement upper", float(movement), "saving upper", float(D * movement))
    return movement


if __name__ == "__main__":
    check(Q("1.5"), Q(".72939"), Q(".685"), Q("3.74e-21"))
    risk_saving = D * check(Q("2.05"), Q(".76139"), Q(".649"), Q("3.88e-24"))
    assert risk_saving < Q("2.52e-26")
