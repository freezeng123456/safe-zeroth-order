"""One private batch with a prescribed probability of worsening the origin.

Use log_inv_p = log(1/p), including math.inf for zero failure probability.
The finite bounds in confidence.md assume real arithmetic and a Haar frame.
"""
from math import exp, isfinite, log, sqrt
from typing import NamedTuple

import numpy as np

from probe import frame


class Plan(NamedTuple):
    centered: bool
    h: float
    beta: float
    curvature: float   # norm bound for clean error, at the requested confidence
    rms: float         # RMS bound including adversarial errors
    radius: float      # norm bound including errors, at the requested confidence
    gap: float         # upper bound on the worst expected gap
    split: bool        # whether the small/large gradient bound was used


def _candidates(d, k, c, ell, centered):
    s = (k-int(centered))/d
    theta = 3*s/(4+sqrt(16-12*s+9*s*s))
    beta = 1+theta
    base = 2*(1-s*(1-theta*theta))
    tau = 1-sqrt(3*s*(1-theta*theta)/4)
    kappa = 1-beta/2
    cap = 3*sqrt(k)/16
    b = sqrt(k/d)*c/(4 if centered else 2)

    def coeff(level):
        if not centered:
            return cap
        return min(cap, 3/8*(sqrt(k/(d-1))+sqrt(8*level/(d-2))))

    m, a = coeff(0.), coeff(ell)
    failure = 0. if a == cap else exp(-ell)
    # Large gradients. The two concentration events cost at most 2/d.
    target = tau*sqrt(max(0., s-sqrt(log(d)/d)))
    slope = a/kappa + coeff(log(d))
    inv = b*(1+1/kappa)
    radii = [min(1., sqrt(b/a)), min(1., sqrt(b/m))] if c else [1/d**2]
    # Minimize RMS on the interval slope*h + inv/h <= target.
    # Trim the boundaries slightly to avoid relying on exact ties in floats.
    goal = target*(1-1e-12)
    disc = goal**2-4*slope*inv
    if c and goal > 0 and disc >= 0:
        den = goal+sqrt(disc)
        lo, hi = 2*inv/den, min(1., den/(2*slope))
        if lo <= hi:
            radii.append(min(hi, max(lo, sqrt(b/m))))

    for h in radii:
        if h <= 0:
            continue
        D, R = m*h+b/h, a*h+b/h
        ideal = base + 4*beta*(.75-theta)*sqrt(s)*D + 2*(beta*D)**2
        gap = min(2+min(6*failure, 4*D),
                  ideal + 4*R**2/(2-beta) + 4*beta*R*D)
        split = False
        if slope*h + inv/h <= target:
            small = base + min(6*failure, 4*D, 4*beta*(tau*sqrt(s)*D+D**2))
            other = max(small, ideal+4/d)
            if other < gap:
                gap, split = other, True
        yield Plan(centered, h, beta, a*h, D, R, gap, split)


def plan(d, c, log_inv_p):
    """Compute a finite certificate without allocating the d by k frame."""
    if not (isinstance(d, (int, np.integer)) and d >= 2 and
            isfinite(c) and c >= 0 and log_inv_p >= 0):
        raise ValueError("invalid dimension, error scale or log(1/p)")
    k = d//2
    choices = list(_candidates(d, k, c, log_inv_p, False))
    if k >= 2 and c:
        choices.extend(_candidates(d, k, c, log_inv_p, True))
    return min(choices, key=lambda item: item.gap)


def _step(z, h, beta, curvature, err):
    """z is in frame coordinates. err is a per-coordinate noise bound."""
    t = np.linalg.norm(z)
    if t == 0:
        return np.zeros_like(z)
    direction = z/t
    weight = np.linalg.norm(direction, 1)
    support = min(curvature, 3*h*weight/16) + err*weight
    length = min(1., beta*t, 2*max(0., t-support))
    return length*direction


def confidence(read, d, c, log_inv_p, rng=None):
    """Make floor(d/2) calls after report zero and return a unit-ball point."""
    policy = plan(d, c, log_inv_p)
    k, h = d//2, policy.h
    Q = frame(d, k, np.random.default_rng() if rng is None else rng)
    y = np.array([read(h*q) for q in Q.T], dtype=float)
    if policy.centered:
        z = (y.mean()-y)/(4*h)
        err = c/(4*h*sqrt(d))
    else:
        z = (1.25*h*h-y)/(4*h)
        err = c/(2*h*sqrt(d))
    return Q @ _step(z, h, policy.beta, policy.curvature, err)
