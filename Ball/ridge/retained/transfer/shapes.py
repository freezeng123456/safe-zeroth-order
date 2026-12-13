"""Six blind objectives. Add g(t, z) to 0.5 * ||x||^2 for t = e.x, z = w.x."""

import numpy as np


def _tilted(near):
    b = 0.0077 if near else 1.54
    p = (b / (2.6**2 - 1.25**2)) * np.array([2.6, -1.25])

    def g(t, z):
        return t * (0.8 * t + 1.25 * z - b) + 0.8 * z * z

    return g, p


def _elliptic(near):
    # Prescribe the exact curvature factor at the optimum, then solve for b.
    h = 0.39999 if near else 0.2
    ratio = 2 * h / (1 + 5 * h)
    q = (0.4 - h) * (0.4 + h) / (h * h)
    t_star = np.sqrt(q / ((2 - ratio)**2 + 4 * ratio**2))
    b = t_star * (1 + h * (4 - 2 * ratio))
    p = np.array([t_star, ratio * t_star])

    def g(t, z):
        # Rationalized to retain small gaps near the origin.
        q = (2 * t - z)**2 + 4 * z * z
        return 0.4 * q / (np.sqrt(1 + q) + 1) - b * t

    return g, p


def _oblique(near):
    b = 0.0062 if near else 1.51
    a, width, mu = 0.22, 0.22, 2.35
    r = 0.6 * b / 1.55
    if near:
        s = 0.8 * b / 1.55
        assert s < a
    else:
        s = (0.8 * b + mu * (a + width / 2)) / (1.55 + mu)
        assert s > a + width
    p = np.array([0.8 * s + 0.6 * r, 0.6 * s - 0.8 * r])

    def g(t, z):
        u = np.maximum(0.8 * t + 0.6 * z - a, 0.0)
        m = np.minimum(u, width)
        tail = u - m
        phi = m * m * m / (6 * width) + 0.5 * tail * (width + tail)
        return 0.275 * (t * t + z * z) + mu * phi - b * t

    return g, p


def suite():
    """Return (unique name, is_near, g, two-coordinate minimizer) per case."""
    cases = []
    for name, build in (("tilted", _tilted), ("elliptic", _elliptic),
                        ("oblique", _oblique)):
        for near in (False, True):
            g, p = build(near)
            cases.append((name + ("_near" if near else "_main"), near, g, p))
    return cases
