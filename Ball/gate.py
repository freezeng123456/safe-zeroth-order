"""One private batch with a pathwise descent guarantee. Requires NumPy."""
from math import isfinite, sqrt

import numpy as np
from probe import frame, project


def gate(read, d, c, rng=None, k=None):
    """Use k new calls after the supplied report zero at the origin.

    Assume 1-strong convexity, 4-smoothness, errors at most c/sqrt(d)
    including at zero, and real arithmetic. No verification call is needed.
    """
    k = d//2 if k is None else k
    if not (d >= 2 and 1 <= k <= d and isfinite(c) and c >= 0):
        raise ValueError("invalid dimension, budget or error scale")
    delta = c/sqrt(d)
    h = min(1., sqrt(8*delta/3)) if delta else 1.e-6
    E = .75*h + 2*delta/h
    s = k/d
    theta = 3*s/(4 + sqrt(16 - 12*s + 9*s*s))
    Q = frame(d, k, np.random.default_rng() if rng is None else rng)
    v = np.array([read(h*q) for q in Q.T], dtype=float)/h - 1.25*h
    # Each directional derivative belongs to [v_i-E, v_i+E].
    w = np.sign(v)*np.maximum(np.abs(v)-E, 0.)
    return project(-((1+theta)/4)*(Q @ w))
