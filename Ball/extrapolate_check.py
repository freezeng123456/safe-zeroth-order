"""Exact arithmetic checks for outputs/Ball/extrapolate.md. Standard library only."""
from fractions import Fraction as Q

A = Q(8, 3)
a = A / 2
GRID = 10**15


def floor_to_grid(x):
    return (x * GRID).__floor__() / Q(GRID)


def certified_block(rho, tail):
    """Round the multiplier upward and the new guarantee downward."""
    T = (1 - rho) * tail
    assert 0 < rho <= rho + T <= Q(1, 2)

    def parameters(ticks):
        beta = 1 + Q(ticks, GRID)
        lam = rho * beta * (beta - 1) / (rho * beta + T)
        C = a * (2 - lam) / (1 - lam)
        return beta, lam, (beta - 1) * (C - T - rho) - (T + rho)

    lo, hi = 0, GRID // 4
    assert parameters(lo)[-1] < 0 <= parameters(hi)[-1]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if parameters(mid)[-1] >= 0:
            hi = mid
        else:
            lo = mid
    beta, lam, sign = parameters(hi)
    B = rho * beta * (1 + lam - beta) + T * lam
    D = rho * beta * (beta - 2 * lam) - T * lam**2 - a * lam * (2 - lam)
    assert 1 <= beta <= Q(5, 4) and 0 <= lam < 1
    assert B == 0 and D <= 0 and sign >= 0
    guarantee = floor_to_grid(T + rho * beta * (2 - beta))
    return guarantee, beta, lam


def finite_blocks(n):
    S = Q(0)
    stages = []
    for j in range(n - 1, -1, -1):
        S, beta, lam = certified_block(Q(1, 2 * n - j), S)
        assert 0 <= S <= Q(n - j, 2 * n - j)
        stages.append((beta, lam))
    return 2 * (1 - S), list(reversed(stages))


def reciprocal(x):
    return 1 / (1 - x - (x / (A - x)) ** 2)


def integral_bounds(endpoint, panels=8192):
    """Use convexity to enclose the integral between midpoint and trapezoid sums."""
    step = endpoint / panels
    lower, upper = 0, 0
    for j in range(panels):
        lower += (GRID * reciprocal((j + Q(1, 2)) * step)).__floor__()
        if j:
            upper += (GRID * reciprocal(j * step)).__ceil__()
    left = step * lower / GRID
    right = step * (Q(upper, GRID) + (reciprocal(Q(0)) + reciprocal(endpoint)) / 2)
    return left, right


def continuous():
    # 2 * arctanh(1/3) with a geometric bound for the positive tail.
    t = Q(1, 3)
    log_lo = 2 * sum(t**j / j for j in range(1, 25, 2))
    log_hi = log_lo + 2 * t**25 / (25 * (1 - t**2))
    S_lo, S_hi = Q(489240728, 10**9), Q(489240731, 10**9)
    assert integral_bounds(S_lo)[1] < log_lo
    assert integral_bounds(S_hi)[0] > log_hi
    # Radial feasibility even with beta <= 5/4.
    assert log_hi < Q(7, 10) and Q(7, 10)**2 < Q(1, 2)
    assert Q(25, 16) * (Q(25, 128) + Q(15, 16) * Q(3, 10) + Q(9, 64) * Q(7, 10)) < Q(9, 10)
    return 2 * (1 - S_hi), 2 * (1 - S_lo)


if __name__ == "__main__":
    for count, upper in [(1, "1.04"), (2, "1.030947"), (4, "1.026242"),
                         (16, "1.022699"), (64, "1.021814")]:
        bound, steps = finite_blocks(count)
        assert bound <= Q(upper)
        print(f"{count} stages: certified gap <= {upper}")
        if count == 2:
            print("two multipliers", [str(beta) for beta, lam in steps])
    print("ODE gap bracket", [str(x) for x in continuous()])
