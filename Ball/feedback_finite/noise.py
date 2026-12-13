"""Finite smooth-class noisy feedback certificates. Run with assertions enabled."""
from fractions import Fraction as F
from math import isqrt
from cap_check import certificate as cap_certificate, weight_bound

GRID = 10**15
CAP = F(8, 10**13)
PLANS = {
    # call counts, c at design, first radius divided by sqrt(c), tilt squared,
    # positive proof parameters gamma (millionths), target
    2048: ([208, 197, 192, 197, 230], '0.00000112', '.703', '.047',
           [3316, 3751, 4528, 5975, 9985], '1.02904'),
    4096: ([293, 289, 279, 273, 275, 291, 348], '0.000059', '.651', '.126',
           [25225, 25873, 29101, 33695, 40896, 54380, 92081], '1.02838'),
}


def sqrt_up(x):
    """Outward rounding by at most 10^(-18)."""
    assert x >= 0
    scale = 10**18
    return F(isqrt((scale**2 * x.numerator) // x.denominator) + 1, scale)


def floor_grid(x):
    return F((x*GRID).__floor__(), GRID)


def errors(b, m, d, c, first_scale, tilt_sq, first):
    """Upper bounds on cross-term scale squared and mean squared error."""
    # t is exactly the radius divided by sqrt(c). Use a rounded rational.
    t = first_scale if first else floor_grid(sqrt_up(F(8,15)*sqrt_up(F(m,d))))
    assert 0 < t*t*c <= 1 - F('.99')**2
    # All linear coefficients below are divided by sqrt(c).
    noise = sqrt_up(F(1, d)) / t
    bias = F(3, 2) * t * sqrt_up(F(1, m-1))
    absolute_moment = F(4, 5) * sqrt_up(F(m, m-1))
    if first:
        assert F(1,b) <= tilt_sq < 1
        inverse_norm_sq = F(b-1, b)/(1 - tilt_sq)
        offset = F(3, 4)*t + noise
        common = c*offset*(offset+2*noise)/(16*tilt_sq)
    else:
        inverse_norm_sq, common = F(1), F(0)
    scale = c*inverse_norm_sq*b/16
    cross2 = scale*(bias + absolute_moment*noise)**2
    second = scale*(bias + noise)**2 + common
    return t, cross2, second


def level(rho, suffix, gamma):
    """B=0 by construction, D<=0 by upward rounding of the step."""
    L, a = 1+gamma, F(4,3)
    q = rho + (1-rho)*suffix
    assert 0 < q <= F(1,2)

    def parameters(ticks):
        delta = F(ticks, GRID)
        beta = 1+delta
        lam = L*rho*delta*beta/(q+L*rho*delta)
        assert 0 <= lam < 1
        return delta, beta, lam, delta*(a*(2-lam)/(1-lam)-q)-q

    lo, hi = 0, GRID//4
    assert parameters(lo)[3] < 0 <= parameters(hi)[3]
    while hi-lo > 1:
        mid = (lo+hi)//2
        if parameters(mid)[3] >= 0:
            hi = mid
        else:
            lo = mid
    delta, beta, lam, sign = parameters(hi)
    assert sign >= 0
    assert q*lam - L*rho*delta*(beta-lam) == 0
    assert L*rho*(beta-lam)**2 - q*lam**2 - a*lam*(2-lam) <= 0
    S = floor_grid(q - L*rho*delta**2)
    assert 0 <= S <= F(1,2)
    return S, beta, lam


def plan(d):
    """Return the certified block sizes, exact steps, and radius scales."""
    bs, raw_c, raw_scale, raw_h2, gammas, raw_target = PLANS[d]
    c, first_scale, h2, target = map(F, (raw_c, raw_scale, raw_h2, raw_target))
    assert sum(bs) == d//2 and len(bs) == len(gammas)
    m, rows = d, []
    for i, (b, g) in enumerate(zip(bs, gammas)):
        r = b if i == 0 else b-1
        assert 1 < b <= m
        t, cross2, second = errors(b, m, d, c, first_scale, h2, i == 0)
        rows.append((b, F(r,m), F(g,10**6), t, cross2, second))
        m -= r
    assert d-m == d//2-len(bs)+1
    S, mass, penalty, schedule = F(0), F(1), F(0), []
    for b, rho, gamma, t, cross2, second in reversed(rows):
        assert gamma > 0
        S, beta, lam = level(rho, S, gamma)
        mass *= 1-lam
        penalty += 2*beta**2*(second + cross2/gamma)
        schedule.append((b, beta, t))
    assert 1-mass <= F('.28')
    gap = 2*(1-S) + penalty + CAP
    assert gap < target
    return gap, 1-mass, penalty, c, h2, schedule[::-1]


def display_up(x):
    q = (x * 10**12).__ceil__()
    return f'{q // 10**12}.{q % 10**12:012d}'


if __name__ == '__main__':
    assert F(2)/F('3.14') < F(4,5)**2
    weight_bound()
    cap_certificate(F('.99'), F('.903'), CAP)
    for d in PLANS:
        gap, weight, penalty, c, h2, steps = plan(d)
        print(f'd={d} c={c} h^2={h2} rank={d//2-len(steps)+1}')
        print('gap_up', display_up(gap), 'alpha_up', display_up(weight),
              'error_penalty_up', display_up(penalty))
        print('calls  beta  radius/sqrt(design c)')
        for b, beta, t in steps:
            print(b, beta, t)
