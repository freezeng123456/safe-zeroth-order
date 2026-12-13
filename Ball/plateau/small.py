"""Rigorous lower bounds for the .14 bridge variant. Standard library only."""
from fractions import Fraction as F
from math import comb

N = 9600  # align piecewise integrands, handle .632 by outward inclusion
S = 10**12
A = F(72, 100)


def floor_ratio(x):
    return x.numerator // x.denominator


def ceil_ratio(x):
    return -floor_ratio(-x)


def beta_bounds(d):
    """Lower E L. Upper E H^2, E (H')^2, and eigenvalue tail probability."""
    n = d//4 - 1
    factor = F((2*n + 1) * comb(2*n, n), N**(2*n + 1))
    lower = hh = ff = tail = 0
    left = mass_low = mass_high = 0
    for j in range(N):
        right = ((j + 1) * (N - j - 1))**n
        mn, mx = sorted((left, right))
        left = right
        mass_low += mn
        mass_high += mx
        if 8 * (j + 1) <= 3 * N:
            # Favorable left correction: subtract an upper bound.
            num = 3 * (27*N - 72*j)**2 * S
            den = 20000 * N * (5*N - 3*(j+1))
            lower -= mx * ((num + den - 1) // den)
        if 24 * j >= 13 * N:
            num = (72*j - 39*N)**2 * S
            den = 10000 * N * (5*N + 2*(j+1))
            lower += mn * (num // den)
        if 11*N <= 24*j < 13*N:
            u, v = sorted((abs(24*j - 12*N), abs(24*(j+1) - 12*N)))
            h = N*N - 2*u*u if 2*u <= N else 2*(N - u)**2
            f = 400 * min(v, N - u)
            hh += mx * h*h
            ff += mx * f*f
        if 125 * (j + 1) > 79 * N:  # include entire bin crossing .632
            tail += mx
    assert mass_low * factor <= 1 <= mass_high * factor
    return (lower * factor / S, hh * factor / N**4,
            ff * factor / (3*N)**2, min(1, 12 * tail * factor))


def chi(z):
    if z <= F(9, 1000):
        return z
    return F(21, 1000) - max(F(33, 1000) - z, 0)**2 / F(48, 1000)


def spherical_bounds(d):
    """Upper E chi(.36 U)^2 and E chi'(.358 U)^2 for a coordinate of S^(d-2)."""
    n = (d - 4)//2
    norm = F((2*n + 1) * comb(2*n, n), 4**n * N**(2*n + 1))
    cap = F(21, 1000)**2
    deficit = slope = 0
    left = N**(2*n)
    # For u >= .1 both the deficit and derivative vanish.
    for j in range(N//10):
        right = (N*N - (j+1)**2)**n
        c = chi(F(36 * (j+1), 100 * N))
        cp = min(1, max(0, F(33*N - 358*j, 24*N)))
        deficit += right * floor_ratio(S * (cap - c*c))
        slope += left * ceil_ratio(S * cp*cp)
        left = right
    return cap - deficit * norm / S, slope * norm / S


def certificate(d):
    assert d % 4 == 0 and N % 240 == 0
    l, hh, ff, p = beta_bounds(d)
    cc, ss = spherical_bounds(d)
    g = (ff * cc + hh * ss) / 2
    # Both curvature choices are valid in every dimension.
    cost = min(45 * g, F(1800, 61) * g + 45 * F(12, 5)**2 * p)
    penalty = 10**6 * l
    lower = penalty - cost
    assert 0 < cc < F(21, 1000)**2 and 0 < ss < 1 and 0 < hh < 1
    assert lower > F(-9, 2)
    return penalty, cost, lower, p, g


def show(x, upper=False, digits=3):
    rounded = (ceil_ratio if upper else floor_ratio)(x * 10**digits)
    whole, fraction = divmod(abs(rounded), 10**digits)
    return ('-' if rounded < 0 else '') + f'{whole}.{fraction:0{digits}d}'


if __name__ == '__main__':
    print('d   1e6 E[L] >=  1e6 correction <=  1e6(gap/2.5-R) >=  net prob <=    E G <=')
    for dimension in (128, 256, 384, 512):
        l, c, bound, p, g = certificate(dimension)
        print(f'{dimension:3} {show(l):>12} {show(c, True):>19} '
              f'{show(bound):>20} {show(p, True, 7):>12} {show(g, True, 6):>10}')
