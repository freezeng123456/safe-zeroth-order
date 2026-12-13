"""Rational checks for the adaptive lower bounds in span.md."""
from fractions import Fraction as Q
from math import comb

D = Q(".00648")
delta2 = Q(".02") ** 2 / 128
assert 2 * D < 1  # Squared norm of the clean minimizer.


def beta_tail(p, a=32, b=32):
    """P[Beta(a, b) > p] by the binomial CDF identity."""
    n = a + b - 1
    return sum(comb(n, j) * p**j * (1 - p)**(n - j) for j in range(a))


def check(alpha, p0, tail_limit, gain_limit, risk_floor):
    assert 0 < alpha <= 3 and Q(1, 2) < p0 < Q(".75")
    em = D / alpha
    ep = em * p0 / (1 - p0)
    assert ((em + ep) / 4)**2 < delta2  # Strict error slack away from zero.
    assert ((ep - em) / 2)**2 < delta2  # Stationary offset at zero.
    assert ((2 * D) / (8 * alpha * (1 - p0)))**2 < delta2

    def phi(p):
        return p / (1 + alpha * (1 - p))

    tail = beta_tail(p0)
    assert tail < tail_limit
    knots = [p0, Q(".75"), Q(1)]
    gain = Q(0)
    for left, right in zip(knots, knots[1:]):
        mass = beta_tail(left) - beta_tail(right)
        first = (beta_tail(left, 33) - beta_tail(right, 33)) / 2
        assert left * mass < first < right * mass
        # Each secant majorizes the convex fractional gain on its interval.
        slope = (phi(right) - phi(left)) / (right - left)
        gain += phi(left) * mass + slope * (first - left * mass)
    risk = D * (1 - gain)
    assert gain < gain_limit and risk > risk_floor > Q(".006453")
    print("alpha", alpha, "p0", p0)
    print("  tail", float(tail), "relative gain upper", float(gain))
    print("  worst gap lower", float(risk))


if __name__ == "__main__":
    check(Q(3), Q(".694529"), Q(".000623"), Q(".00023636"), Q(".00647846"))
    check(Q("2.55"), Q(".6406"), Q(".01110"), Q(".003957"), Q(".00645436"))
