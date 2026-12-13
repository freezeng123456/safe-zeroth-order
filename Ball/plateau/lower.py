"""Rational upper certificates for the two-batch gain in lower.md."""

from fractions import Fraction as Q
from math import ceil, floor, isqrt


def sqrt_upper(x):
    scale = 10**12
    return Q(1 + isqrt(floor(x * scale**2)), scale)


def exp_minus_upper(x):
    # exp(-x) <= (1+x/m)^(-m) for x >= 0.
    m = 1024
    return (1 + x / m) ** (-m)


def certificate(d):
    assert d % 2 == 0 and d >= 3000
    k = d // 2
    b = Q(6, 1000)
    rank = (k - Q(27, 100)**2 * d + 1) / (2 * (d - 1)) + Q(1, d - k - 1)
    variance = Q(1, 2 * (d + 2))
    fourth = Q(3, 4 * (d + 2) * (d + 6))
    axis = sum(
        Q(5, 14 * (d - 1))
        * (1 + B * sqrt_upper(variance) + B**2 * (variance / 4 + fourth))
        for B in (1600, 2304)
    )
    tails = 2 / b**2 * (
        Q(72, d**2) * exp_minus_upper(Q(d, 576)) + d * exp_minus_upper(Q(49*d, 5000))
    )
    return rank, axis, tails


def rounded_up(x):
    # Display an upper bound without passing through binary floats.
    n = ceil(x * 10**9)
    return f"{n // 10**9}.{n % 10**9:09d}"


if __name__ == "__main__":
    print("d_min   rank          axis          tails         total         threshold")
    for d, threshold in [(3000, 263), (5000, 232), (10000, 219), (20000, 215)]:
        parts = certificate(d)
        total = sum(parts)
        assert total < Q(threshold, 1000)
        print(f"{d:5d}   " + "   ".join(map(rounded_up, (*parts, total, Q(threshold, 1000)))))
