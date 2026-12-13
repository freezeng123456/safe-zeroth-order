"""Final-output guard for the two schedules in noise.py. Run with assertions enabled."""
from fractions import Fraction as F
from noise import plan, sqrt_up, display_up


# Gate, upper bounds for E and B, drift fraction, projected-signal fraction,
# and the original outward-rounded noise.py guarantee.
DESIGNS = {
    2048: ('.012', '.0047', '.0055', '1', '.01', '1.029039849607'),
    4096: ('.115', '.047', '.054', '.28', '.38', '1.028373481586'),
}
RADIUS = F('.99')
BETA_MAX = F('1.22')
EVENT = F(1, 10**24)


def check_tail(m, r, x, *, lower):
    """Beta(r/2,(m-r)/2) Chernoff bound, squared to remove square roots."""
    p = F(r, m)
    assert 0 < p < 1 and 0 < x < 1
    assert x < p if lower else x > p
    assert (x/p)**r * ((1-x)/(1-p))**(m-r) < EVENT**2


def certificate(d):
    gate, E, B, drift, signal, target = map(F, DESIGNS[d])
    gap, _, _, c, h2, schedule = plan(d)
    m, events = d, 1
    E2 = B2 = F(0)
    for j, (b, beta, t) in enumerate(schedule):
        r = b if j == 0 else b-1
        kappa = 2 if j == 0 else 1
        K2 = F(b-1, b)/(1-h2) if j == 0 else F(1)
        # eta = t sqrt(c). Bound each block deterministically.
        error2 = K2*b*c/16 * (F(3,4)*t + kappa*sqrt_up(F(1,d))/t)**2
        E2 += error2
        B2 += beta**2 * error2
        assert 1 <= beta <= BETA_MAX
        assert beta*(4-2*beta) >= F('1.90')
        if j and drift < 1:
            check_tail(m, r, drift, lower=False)
            events += 1
        m -= r

    assert E2 < E**2 and B2 < B**2
    assert F('1.90')*gate > 4*B
    assert (4/BETA_MAX - 2 - 1/RADIUS**2)*RADIUS > 4*E
    assert BETA_MAX*gate < RADIUS

    # On fallback and all drift events, bound ||P grad f(0)||/4.
    bound = gate + E + F(3,8)*BETA_MAX*gate*sqrt_up((len(schedule)-1)*drift)
    assert bound**2 < F(3,8)**2 * signal
    check_tail(d, d-m, signal, lower=True)
    assert events <= 7
    total = gap + 2*events*EVENT
    assert 1 < total < target
    return gate, events, total


if __name__ == '__main__':
    for dimension in DESIGNS:
        gate, events, total = certificate(dimension)
        print(f'd={dimension} gate={float(gate):g} '
              f'fallback_if_initial_gap_gt_1 < {events}e-24 '
              f'gap_up={display_up(total)}')
