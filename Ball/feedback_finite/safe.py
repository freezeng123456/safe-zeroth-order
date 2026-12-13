"""Five safe blocks at d=2048. Run with assertions enabled, standard library only."""
from fractions import Fraction as F

from angular import certificate as fixed_certificate
from cap_check import certificate as cap_certificate


CALLS = (205, 205, 205, 205, 204)
BETAS = tuple(map(F, ('1.217990006431073', '1.189784801122367',
                      '1.155908642174676', '1.114608283676864', '1.063613033811439')))
RADIUS, CAP = F('.99'), F(8, 10**13)


def certificate(c_star, gamma):
    d, m = 2048, 2048
    assert c_star > 0 and gamma > 0 and 45**2 < d
    assert sum(CALLS) == d//2 and len(CALLS) == len(BETAS) == 5
    rows = []
    for j, (b, beta) in enumerate(zip(CALLS, BETAS)):
        kappa, r = (2, b) if j == 0 else (1, b - 1)
        eta2 = 4*kappa*c_star/135
        assert 0 < eta2 <= 1 - RADIUS**2 and 1 < b <= m
        assert 1 < beta <= F(5, 4) and 2 + 1/RADIUS**2 < 4/beta
        error2 = 4*F(9, 64)*b*eta2
        assert error2 == kappa*b*c_star/60
        rows.append((F(r, m), beta, error2))
        m -= r
    assert d - m == 1020

    S, mass, cost = F(0), F(1), F(0)
    L = 1 + gamma
    for rho, beta, error2 in reversed(rows):
        q, delta = rho + (1-rho)*S, beta - 1
        lam = L*rho*delta*beta/(q + L*rho*delta)
        assert 0 < lam < 1
        assert q*lam == L*rho*delta*(beta-lam)
        assert L*rho*(beta-lam)**2 - q*lam**2 - F(4, 3)*lam*(2-lam) <= 0
        S = q - L*rho*delta**2
        assert 0 <= S <= F(1, 2)
        mass *= 1 - lam
        cost += 2*(1+1/gamma)*beta**2*error2
    assert 1 - mass <= F('.28')
    return 2*(1-S) + cost + CAP, 1-mass


if __name__ == '__main__':
    cap_certificate(RADIUS, F('.903'), CAP)
    lower = fixed_certificate()['gap_lower']
    assert lower > F('1.02912')
    for c_star, gamma, target in [(F('1e-10'), F('.0005'), F('1.0289')),
                                   (F('1e-8'), F('.005'), F('1.0291'))]:
        gap, weight = certificate(c_star, gamma)
        assert gap < target < lower
        print(f'c <= {float(c_star):g}   weight {float(weight):.9f}   '
              f'gap {float(gap):.12f} < {float(target)} < 1.02912')
