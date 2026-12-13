"""Safe two-batch solver from narrow.md, using a radius-.63 simplex.

The input is a callable for paid reports and a free reading y(0)=0. Each
report may err by c/sqrt(d), including the first. Assumptions: 1-strong
convexity, 4-Lipschitz gradient, unconstrained minimizer in the unit ball.
Use solve(read, d, c, seed=...). Result.guaranteed bounds clean decrease
from below. Only narrow.md's stated parameters have its finite risk bound.
"""
import numpy as np
if __package__:
    from .band import Result, simplex, direction, signed
else:
    from band import Result, simplex, direction, signed

R = .63
ROUND = 64 * np.finfo(float).eps


def radii(pilot_mean, delta):
    """Accept one pilot mean or a vector of means. Return a, b and z."""
    z = np.clip(2 * np.asarray(pilot_mean) / R**2, 1.1, 3.9)
    if delta == 0:
        h = np.full_like(z, 1.e-6)
        return h, h, z
    # Limit both radii for large c, retaining the same ratio. This cap
    # is inactive in the narrow.md guarantee and the retrospective tests.
    left = (z - 1) / 3
    right = (4 - z) / 3
    C = 3 * left * right
    t = np.minimum(np.sqrt(delta) * np.sqrt(8 / C),
                   (1 - ROUND) / np.maximum(left, right))
    return t * left, t * right, z


def certificate(ym, yp, a, b, delta):
    """Return the verified slope magnitude and the sign of the output.

    With exact reports use the symmetric limiting rule at h=1e-6, as in
    band.py. With positive noise keep the forward direction of narrow.md.
    """
    if delta == 0:
        step, m, _ = signed(ym, yp, a, delta)
        return m, np.sign(step)
    t = a + b
    raw = (ym - yp - 2 * delta - 2*a*a + .5*b*b) / t
    scale = (abs(ym) + abs(yp) + 2 * delta + 2*a*a + .5*b*b) / t
    m = np.where(raw > ROUND * scale, raw, 0.)
    return m, np.ones_like(m)


def move(m, sign, divisor=4.):
    """Signed step and certified decrease. The study also uses divisor 2.55."""
    if not (np.isfinite(divisor) and divisor >= 2):
        raise ValueError('unsafe step multiplier')
    length = np.minimum(1 - ROUND, m / divisor)
    return sign * length, length * (m - 2*length)


def solve(read, d=128, c=.02, *, seed=None):
    """Use floor(d/2) paid queries in two batches. No gap input required."""
    if not isinstance(d, int) or d < 8 or not np.isfinite(c) or c < 0:
        raise ValueError('require integer d >= 8 and finite c >= 0')
    k = d // 2
    n = k - 2
    delta = c / np.sqrt(d)
    V, H = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, n-1)),
                        mode='reduced')
    V *= np.where(np.diag(H) < 0, -1., 1.)
    U = simplex(n)
    sites = R * (V @ U)
    y = np.asarray([read(p) for p in sites.T], dtype=float)
    if y.shape != (n,) or not np.isfinite(y).all():
        raise ValueError('invalid pilot report')
    v = V @ direction(y, U, R)[0]
    v /= np.linalg.norm(v)
    a, b, _ = radii(y.mean(), delta)
    ym, yp = float(read(-a*v)), float(read(b*v))
    if not np.isfinite([ym, yp]).all():
        raise ValueError('invalid confirmation')
    m, sign = certificate(ym, yp, a, b, delta)
    t, benefit = move(m, sign)
    return Result(t*v, k, float(m), float(benefit))
