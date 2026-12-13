"""Rational lower bounds for the shifted-simplex proof in shifted.md."""

from fractions import Fraction as Q
from math import comb, factorial, isqrt


def beta_tail(x):
    """Probability that a Beta(30, 34) variable exceeds x."""
    return sum(comb(63, j) * x**j * (1 - x)**(63 - j) for j in range(30))


def lower_root(x):
    scale = 10**10
    return Q(isqrt((x * scale**2).__floor__()), scale)


def seed_mass(p):
    """Lower bound, one sign only, for .21/sqrt(p) <= Y <= .45."""
    coefficient = 4**29 * factorial(29)**2 / (Q(22, 7) * factorial(58))
    # Right endpoint sum, dropping any partial first interval.
    return coefficient / 1000 * sum(
        (1 - Q(j, 1000)**2)**29 for j in range(1, 451)
        if p * Q(j-1, 1000)**2 >= seed**2
    )


g, delta = Q(".11384"), Q(".001768")
seed, c, r, width = map(Q, [".21", ".9", ".43", ".32"])
top = Q(".75")
assert g**2 < 2 * Q(".00648")
assert delta**2 > Q(".02")**2 / 128
assert c*c + r*r < 1
assert g*seed > delta
assert Q("2.5") + 4*delta < 3 < 4 - 3*top*Q(".45")**2 - 4*delta

z = Q(".369")
assert z*z*top < width**2
coef = Q(factorial(58), 4**29 * factorial(29) * factorial(28))
bad = 60 * coef * (1-z*z)**29 / (58*z)
assert bad < Q(".122")

print("beta offset Pmin error2_upper alignment2_lower event_lower slope_lower gain_lower")
for beta, mult, p, rho, target in [
        ("2.5", 1, ".60", ".962", "4.2e-8"),
        ("4",   1, ".71", ".961", "4.9e-11"),
        ("2.5", 2, ".62", ".921", "1.3e-8"),
        ("4",   2, ".72", ".919", "1.8e-11")]:
    beta, p, rho, target = map(Q, [beta, p, rho, target])
    alpha, noise = beta - 1, mult*delta
    s, b = g + alpha*c*seed, alpha*r
    kappa = b*width / s
    assert 0 < kappa < 1 and Q(1, 2) < rho < 1
    assert (2*rho - 1)**2 < 1 - 2*alpha*noise/(s - b*width)**2
    C = (3 - 2*kappa) / (1 - kappa)**2
    err = (noise / (rho*s))**2 * (1 + (59 + top*C*(b/s)**2) / r**2)
    U = p - err
    assert 0 < U < 1
    h, H = (Q(".036"), Q(".129")) if beta == Q("2.5") else (Q(".046"), Q(".104"))
    curv = beta - alpha*U
    assert 1 <= curv <= 2 and 0 < h < H < 1
    slope = g * lower_root(U)
    m = slope - ((4-curv)*h*h + (curv-1)*H*H + 8*delta)/(2*(h+H))
    assert 0 < m < slope
    prob = (beta_tail(p)-beta_tail(top)) * seed_mass(p) * (1-bad)
    gain = prob * m * (slope - m/2) / Q("2.1")
    assert gain > target > Q("1.464e-12")
    print(float(beta), mult-1, float(p), *(f"{float(x):.9g}" for x in
          [err, U, prob, m, gain]))


def upper_root(x):
    return lower_root(x) + Q(1, 10**10)


# Linear estimator for all 1 <= beta <= 4, including unknown offset.
c, r, p, top = map(Q, [".975", ".22", ".735", ".765"])
assert c*c + r*r < 1
gap_margin = Q("2e-12")
assert g*g < 2*(Q(".00648")-gap_margin)
assert upper_root(Q(".02")**2/128) + 2*gap_margin/g < delta
eps, tmax, ax = map(Q, [".016", ".4", ".047"])
assert delta/g < eps and top*Q(".45")**2 < tmax**2
assert tmax + eps < Q(1, 2)
ratio = max(4*delta/g, eps*(2*tmax + eps)/(c*seed)) / (1 - (tmax+eps)**2)
assert eps*(2+eps/seed) + c*(tmax+eps)**2 * ratio < ax
factor = Q("1.4")
alias = (top-seed**2) * upper_root(Q(3, 61) - Q(1, 59)) * factor
prob = (beta_tail(p)-beta_tail(top)) * seed_mass(p) * (1-1/factor**2)
assert prob > Q("4.3e-8")
h, H = Q(".046"), Q(".104")
ends = list(map(Q, ["1", "1.1", "1.2", "1.3", "1.4", "1.5",
                    "1.75", "2", "2.5", "3.2", "3.7", "4"]))
print("linear: beta_low beta_high alignment2_lower event_lower slope_lower gain_lower")
for lo, hi in zip(ends, ends[1:]):
    noise = upper_root(Q(59))*delta / (r*(g+(lo-1)*c*seed))
    bias = (hi-1)*r*alias / (2*(g+(hi-1)*c*seed))
    U = p - ax**2 - (noise+bias)**2
    curv = hi - (hi-1)*U
    assert 0 < U < 1 and 1 <= curv <= 2
    slope = g * lower_root(U)
    m = slope - ((4-curv)*h*h + (curv-1)*H*H + 8*delta)/(2*(h+H))
    assert 0 < m < slope
    gain = prob * m * (slope - m/2) / Q("2.1")
    assert gain > gap_margin
    print(float(lo), float(hi), *(f"{float(x):.9g}" for x in [U, prob, m, gain]))
