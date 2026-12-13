"""Two paid batches, exact-value model of parallel_upper.md.

The solver works in a private Haar k-frame. The first callback returns
values along its n pilot axes. The second takes the chosen unit pilot
direction and returns the j values at a*u + b*v0 + c*v_i, in index order.
Here v0 is constant 1/sqrt(j) in the fresh block, v_i is sqrt(j/(j-1))
times the centered i-th axis. The returned action is in frame coordinates.
The self-test simulates the orientation in this frame using O(d) memory and
time, with no dense frame or simplex. Floating-point checks only.
"""
from math import fsum, sqrt
from random import Random

A, E, B, C = .05, .45, .541, 3.123
a, b, c = .886, .45, .06
half_norm2 = (a*a + b*b + c*c)/2


def norm2(x):
    return fsum(t*t for t in x)


def psi_a(t):
    if t <= A:
        return 1.5*t
    return t + .125 - .625*max(E-t, 0.)**2


def inverse_a(y):
    if y <= 1.5*A:
        return y/1.5
    if y >= E + .125:
        return y - .125
    z = y - 1.5*A
    return A + 2*z/(1.5 + sqrt(2.25-2.5*z))


def shift(t):
    return inverse_a(1.5*t - 1.5*max(t-B, 0.)**2) - t


def action(y):
    length2 = norm2(y)
    scale = min(1.5, max(1., 1.5625/(1+1.25*min(length2, 1.))))
    scale /= max(1., sqrt(length2))
    return [scale*t for t in y]


def solve(d, pilot_batch, second_batch):
    """Read exactly floor(d/2) values. Both callbacks return iterables."""
    n = 85*d//1000
    j = d//2 - n
    if n < 1 or j < 2:
        raise ValueError("Need one pilot and at least two fresh axes")
    pilot = [(.5*A*A - y)/(1.5*A) for y in pilot_batch(n, A)]
    if len(pilot) != n:
        raise ValueError("Wrong pilot batch size")
    m = sqrt(norm2(pilot))
    u = [x/m for x in pilot] if m else [1.] + [0.]*(n-1)
    y = [inverse_a(half_norm2 - f) - a*m for f in second_batch(u, j)]
    if len(y) != j:
        raise ValueError("Wrong second batch size")
    mean = fsum(y)/j
    common = mean/(b*sqrt(j))
    scale = sqrt((j-1)/j)/c
    return action(pilot + [common + (yi-mean)*scale for yi in y])


def check_frame(d, ell, q):
    """Verify actual value calls against independently decoded coordinates."""
    n = 85*d//1000
    j = d//2 - n
    assert len(ell) == d//2 and norm2(ell) <= 1 + 1e-12
    pilot, fresh = ell[:n], ell[n:]
    g = fsum(fresh)/sqrt(j)
    z = [(x-g/sqrt(j))*sqrt(j/(j-1)) for x in fresh]
    calls = []

    def value(t, half):
        calls.append(half)
        return half - psi_a(t + q*shift(t))

    def first(count, radius):
        assert count == n and not calls
        return [value(radius*x, radius**2/2) for x in pilot]

    def second(u, size):
        assert size == j and len(calls) == n and abs(norm2(u)-1) < 1e-12
        center = a*fsum(x*y for x, y in zip(u, pilot)) + b*g
        return [value(center+c*zi, half_norm2) for zi in z]

    x = solve(d, first, second)
    assert len(calls) == d//2 and max(calls) <= .5
    assert norm2(x) <= 1+1e-12
    # Check the exact shift identity, including clipping and the A action.
    t = a*sqrt(norm2(pilot)) + b*g
    shifts = [shift(t+c*zi) for zi in z]
    avg = fsum(shifts)/j
    h = [avg/(b*sqrt(j)) + (v-avg)*sqrt((j-1)/j)/c for v in shifts]
    target = action(pilot + [y+q*w for y, w in zip(fresh, h)])
    assert norm2([x1-x2 for x1, x2 in zip(target, x)]) < 1e-21

    def gap(y, weight):
        l = fsum(xi*ei for xi, ei in zip(y, ell))
        best = (1+(C-1)*weight)/(1+3*weight)
        def signal(t):
            return psi_a(t + weight*shift(t))
        return .5*(norm2(y)-best**2) - signal(l) + signal(best)

    excess = gap(x, q) - gap(action(ell), 0.)
    assert excess <= 5*q + 1e-12
    if q == 0:
        assert abs(excess) < 1e-12
    if .45 <= norm2(ell) <= .55 and .06 <= norm2(pilot) <= .11 \
            and abs(g) <= .04 and max(map(abs, z)) <= .05:
        H, L = norm2(h), fsum(v*y for v, y in zip(h, fresh))
        assert abs(excess-q*central(norm2(ell), H, L, q)) < 1e-12
    return excess


def central(P, H, L, q):
    return (.280119625 - P/2 - .096141125*(1-q)/(1+3*q)
            + q*(H-L)/2 + 1.5*max(P+q*L-B, 0.)**2)


if __name__ == "__main__":
    t = a*sqrt(.085)
    r = 1.5/sqrt(2.25-3.75*(t-A))-1
    H, L = (shift(t)/b)**2 + .415*r*r, .415*r
    assert .025859 < H < .025860 and .098633 < L < .098634
    assert -24*.096141125/64 + 3*L*L < 0
    assert .096141125/4 + (H-L)/2 + 3*L*(L-.041) > .0046
    assert central(.5, H, L, 1.) < -.001284
    print(f"limit H={H:.10f} L={L:.10f} max={central(.5,H,L,1.):.10f}")

    rng = Random(209732)
    checks = 0
    for d in (12, 127, 128, 30000, 30001):
        raw = [rng.gauss(0., 1.) for _ in range(d)]
        length = sqrt(norm2(raw))
        k = d//2
        cases = [[x/length for x in raw[:k]], [0.]*k,
                 [1.]+[0.]*(k-1), [0.]*(k-1)+[1.]]
        for ell in cases:
            for q in (0., 1e-9, .25, .5, .9, 1.):
                check_frame(d, ell, q)
                checks += 1
    print(f"passed {checks} call-count, feasibility, decoder and gap checks")
