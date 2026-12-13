"""Exact arithmetic for cap.md. Only standard library modules are required."""
from fractions import Fraction as F
from math import comb, factorial as fac


def log_bounds(x, terms=8):
    """Enclose log(x) for x>=1 by summing 2 atanh((x-1)/(x+1))."""
    t = (x - 1) / (x + 1)
    assert 0 <= t < 1
    lo = 2 * sum(t**i / i for i in range(1, 2 * terms, 2))
    return lo, lo + 2 * t**(2 * terms + 1) / ((2 * terms + 1) * (1 - t*t))


def weight_bound():
    upper = F(24, 25) * (log_bounds(F(13, 8))[1] + F(3, 13) - F(3, 8))
    assert upper < log_bounds(F(2000, 1441))[0]
    assert F(559, 2000) + F(2 * 2 * 10**11, 10**15) < F(7, 25)


def upper_partial_second(b, x):
    """E[(X-x)_+^2] for X ~ Beta(b,b), b a positive integer."""
    assert b > 0 and 0 < x < 1
    normalizer = F(fac(2 * b - 1), fac(b - 1)**2)
    return normalizer * sum(
        comb(b - 1, i) * x**(b - 1 - i) * (1 - x)**(b + i + 2)
        * F(fac(i + 2) * fac(b - 1), fac(b + i + 2))
        for i in range(b)
    )


def certificate(radius, threshold, claim):
    a = F(7, 25)
    x = threshold**2
    assert x > F(4, 5)
    assert radius - (1 - a) * threshold > 0
    assert a*a*(25*x + 24*radius**2 + 15) < 40*(radius - (1 - a)*threshold)**2
    cost = upper_partial_second(32, x) / x
    assert cost < claim
    print(f'cap {float(radius)}  threshold {float(threshold)}  '
          f'gap coefficient {float(cost):.10g} < {float(claim):g}')


if __name__ == '__main__':
    weight_bound()
    certificate(F(99, 100), F(903, 1000), F(8, 10**13))
    certificate(F(999, 1000), F(912, 1000), F(6, 10**14))
