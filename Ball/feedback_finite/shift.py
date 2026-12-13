"""Rational verification of the fixed-batch lower bounds in shift.md.

All nonrational quantities are enclosed from the conservative side before
they enter the certificate. The reported decimal endpoints round outwards.
"""

from fractions import Fraction as Q
from math import isqrt


def roots(x):
    """Enclose a positive square root on a rational grid."""
    unit = 10**15
    k = isqrt((x.numerator * unit**2) // x.denominator)
    return Q(k, unit), Q(k + 1, unit)


def exp_lower(x, degree=42):
    assert x > 0
    total = term = Q(1)
    for j in range(1, degree + 1):
        term *= x / j
        total += term
    return total


def log_upper(x):
    """Upper bound log(x) by comparing a Taylor lower bound for exp."""
    lo, hi = 0, 10_000_000
    assert 1 < x < exp_lower(Q(10))
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if exp_lower(Q(mid, 10**6)) > x:
            hi = mid
        else:
            lo = mid
    return Q(hi, 10**6)


def certify(d, t, eta):
    """Return a lower endpoint and the main terms, in exact arithmetic."""
    t, eta = Q(t), Q(eta)
    assert d % 2 == 0 and d > 4 and 0 < t < 1 and 0 < eta < 1
    k, n = d // 2, d - 2
    H2 = 1 - t + t*t
    lam2, mu2 = (1-t)/(2-t), 1/(2-t)
    lam_lo, lam = roots(lam2)
    mu = roots(mu2)[1]
    g_lo, g = roots((1-t)**3 / H2)
    a = eta + Q(4, 3)*t*roots((2-t)/H2)[1]
    # v dot u = 1 / sqrt(H2 (2-t)), so the true minimum is at u.
    assert a*a*H2*(2-t) < 1
    assert 4*g_lo - 3*eta*lam > 0
    central = 2 - Q(3, 2)*a*a - (4*g-3*eta*lam_lo)**2 / (16-6*lam2)

    U = Q(1, 2) + roots(Q(14, d))[1]
    root_u = roots(U)[1]
    delta = roots(28*U/(d-1))[1]
    assert U < 1 and lam2*(1-U) > mu2*delta**2
    omega = lam*root_u + mu*delta
    D = 4 - 3*omega**2
    assert D > 3*mu2*U
    L = max(eta, g*root_u*omega - eta)
    weight = 18*mu2*L**2 / (D*(D-3*mu2*U))

    assert g_lo*lam_lo/2 > eta
    c = (g*lam/2-eta)/(4-Q(3, 2)*lam2)
    assert 2 + 24*c*c < 3
    c1 = g*lam + 3*lam2*c
    c2 = g*mu + 6*lam*mu*c
    c3 = 3*mu2*c
    variance = Q(1, 2*(d+2))
    # Drop the nonpositive term -2*c1*c3*variance/(d-1).
    moment = (c1*c1*variance + c2*c2*(Q(1, 4)-variance)/(d-1)
              + 3*c3*c3*(Q(1, 4)+variance)/(d*d-1))
    scalar = 6*(3*c*c*mu2/(2*(d-1)) + moment/D)

    # Use pi > 3.14. This follows, for example, from the alternating
    # series in pi = 16 arctan(1/5) - 4 arctan(1/239).
    assert 16*(Q(1, 5)-Q(1, 375))-Q(4, 239) > Q('3.14')
    cap_sq = d/(2*Q('3.14'))*(1-eta*eta)**(d-1)/((d-1)*eta)**2
    p = roots(cap_sq)[1]
    kl = d*lam2*eta*eta/2
    assert 0 < kl < 4 and 0 < p < Q(1, 3**4)
    alpha = Q(93, 100)
    posterior = (k*p/(alpha*n) *
                 (2*(1+log_upper(1/p)-kl)+log_upper(1/(1-alpha))))
    bad = (12 + 6*mu2/D)/exp_lower(Q(14), 96)
    low = central - scalar - weight*posterior - bad
    return dict(lower=low, central=central, scalar=scalar, cap=p,
                posterior=posterior, weight=weight, adverse=bad)


CASES = [
    # d, t, eta, certified lower endpoint
    (1024, '.1471', '.0964', '1.01838'),
    (2048, '.1629', '.0676', '1.02415'),
    (3072, '.1696', '.0554', '1.02678'),
    (3328, '.1708', '.0533', '1.02725'),
    (4096, '.1736', '.0482', '1.02838'),
    (6144, '.1782', '.0398', '1.03031'),
    (8192, '.1809', '.0348', '1.03148'),
    (16384, '.1862', '.0252', '1.03376'),
]


def decimal(x, up):
    scale = 10**9
    units = x.numerator*scale // x.denominator + int(up)
    return f"{units//scale}.{units%scale:09}"


if __name__ == '__main__':
    for d, t, eta, target in CASES:
        result = certify(d, Q(t), Q(eta))
        assert result['lower'] > Q(target)
        print(d, *(key + ('<' if up else '>') + decimal(value, up)
                   for key, value in result.items()
                   for up in [key not in ('lower', 'central')]))
