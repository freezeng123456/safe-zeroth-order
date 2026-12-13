"""Outward rational check of the fixed-batch angular lower bound in angular.md."""
from fractions import Fraction as Q
from math import isqrt


def root_down(x):
    assert x >= 0
    scale = 10**15
    return Q(isqrt(x.numerator * scale**2 // x.denominator), scale)


def root_up(x):
    return root_down(x) + Q(1, 10**15)


def exp_down(x):
    assert x >= 0
    total = term = Q(1)
    for j in range(1, 101):
        term *= x / j
        total += term
    return total


def certificate():
    d, k = 2048, 1024
    D, N = d - 1, d - 2
    a, B, eta, c = map(Q, ('.188', '.190', '.078', '.818'))
    s, ell = Q(1, 2), Q(3, 4)
    b2 = a*a + B*B
    l2, m2 = a*a / b2, B*B / b2
    A0, A1 = root_down(1 - B*B), root_up(1 - B*B)
    G0, G1 = A0 - a, A1 - a
    tau2 = eta*eta / (1 - eta*eta)
    tau0, tau1 = root_down(tau2), root_up(tau2)
    # u - q/ell lies in the support cone, by the triangle inequality.
    assert a*A0 + B*B - b2/ell > eta*(root_up(b2) + b2/ell)
    assert G0 > 0

    # Two integrations by parts beyond the first cap term.
    pbar = Q('.000206')
    factor = 1 - (1-eta**2)/((d+1)*eta**2)*(1-3*(1-eta**2)/((d+3)*eta**2))
    assert 0 < factor < 1
    assert (1-eta**2)**D * factor**2 < pbar**2 * (2*Q('3.14')*D*eta**2)
    assert exp_down(Q('8.49')) * pbar > 1
    assert exp_down(Q(3)) > 20
    tilt = d*l2*eta**2/2
    assert tilt < 4 and pbar < Q(1, 3**4)
    alpha = Q('.95')
    leakage = k*pbar*(2*(1+Q('8.49')-tilt)+3+1)/(alpha*N)
    assert leakage < Q('.001825')

    # Concentration of R and V.
    Rmax, Vmax = Q('.588'), Q('.574')
    Rmin = 1 - Rmax
    var_proxy = l2/(8*(k+1)) + m2*Rmax/D
    dv = Vmax-root_up(l2*s)
    assert dv > 0 and Rmin > 0
    eps = Q(2)/exp_down((k+1)*(2*Rmax-1)**2/2)
    eps += Q(1)/exp_down(dv**2/(2*var_proxy))
    eps += Q(1)/exp_down(D*l2*Rmin/(2*m2*Rmax))
    eps = Q((eps.numerator*10**12 + eps.denominator-1)//eps.denominator, 10**12)
    assert eps < Q('0.000002')

    # Tangent and remainder for E[R sqrt(1-V^2)].
    var = Q(1, 2*(d+2))
    v02 = l2*s
    f0, fmin = root_down(1-v02), root_down(1-Vmax*Vmax)
    assert fmin > 0
    delta = l2*var + m2*(s*s-var)/D
    delta2 = l2*l2*s*var + 2*l2*m2*(s*s-var)/D + 3*m2*m2*s**3/(D*(D+2))
    ERF = s*f0 - delta/(2*f0) - delta2/(2*f0*(f0+fmin)**2) - eps/(2*f0**3)
    ERj = ERF + tau0*root_down(l2*s**3)
    ERV2 = s*v02 + delta
    ERj2 = s - (1-tau2)*ERV2 + 2*tau1*root_up((s-ERV2)*ERV2)
    assert ERj > 0
    base = 2*(1 - b2/ell - 4*G1**2*s + 6*c*G0*ERj
              - 2*c*tau1*root_up(b2*s) - ell*c*c*((1+tau2)*s+3*ERj2))
    # On bad events mu ||m|| <= F removes the small denominator.
    f = Vmax/fmin - tau0
    assert Vmax > 2*tau1
    charge = 8*ell**2*c*c*(m2*Rmax*f*f*leakage + (1+tau2)*eps)
    lower = base - charge
    assert base > Q('1.0297655')
    assert charge < Q('.0006358')
    assert lower > Q('1.02912')
    return {'bad_probability_upper': eps, 'posterior_upper': leakage,
            'base_lower': base, 'charge_upper': charge, 'gap_lower': lower}


if __name__ == '__main__':
    for key, value in certificate().items():
        print(f'{key} {float(value):.12f}')
