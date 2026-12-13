"""Tilted pairs with two checked candidates. See README.md for scope.

The clean function is fixed before private draws. The solver receives read(x)
for paid sites and an implicit supplied y(0)=0. Use a fresh seed in practice.
"""
from typing import NamedTuple
import numpy as np

R = .95
A = .015
ROUND = 64*np.finfo(float).eps


class Result(NamedTuple):
    x: np.ndarray
    calls: int
    margin: float
    guaranteed: float
    augmented: bool


def radius(delta):
    return np.sqrt(8*delta/3) if delta else 1.e-6


def check(ym, yp, h, delta):
    """Return step length, verified slope, and a full-class decrease bound."""
    raw = (ym-yp)/(2*h) - delta/h - .75*h
    tol = ROUND*((abs(ym)+abs(yp)+2*delta)/h+h)
    m = np.where(raw>tol, raw, 0.)
    length = np.minimum(1-ROUND, np.minimum(m, .25*(m+.75*h)))
    # m <= .75h implies length <= .375h and the secant coefficient <= 25/26.
    coefficient = np.where(m<=.75*h, 25/26, 2.)
    return length, m, length*(m-coefficient*length)


def coefficients(ym, yp):
    """Frame coordinates from the 2n pilot reports, pair axis last."""
    main = (ym-yp)/(2*R)
    avg = .5*(ym+yp)
    side = (avg.mean(axis=-1, keepdims=True)-avg)/A
    return main, side


def solve(read, d=128, c=.02, *, seed=None):
    """Two nonoverlapping batches of 2n and 4 readings. Bound at d=128, c=.02."""
    if not isinstance(d, int) or d<16 or not 0<=c<=.02:
        raise ValueError('require integer d>=16 and 0<=c<=.02')
    n = (d//2-4)//2
    delta = c/np.sqrt(d)
    h = radius(delta)
    Q, T = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, 2*n)),
                        mode='reduced')
    Q *= np.where(np.diag(T)<0, -1., 1.)
    U, V = Q[:, :n], Q[:, n:]
    reports = np.array([(read(-R*u+A*v), read(R*u+A*v))
                        for u,v in zip(U.T,V.T)], float)
    if reports.shape!=(n, 2) or not np.isfinite(reports).all():
        raise ValueError('bad pilot reports')
    main, side = coefficients(*reports.T)
    z = U@main
    def unit(w):
        norm = np.linalg.norm(w)
        return w/norm if norm else U[:,0]
    rays = (unit(z), unit(z+V@side))
    late = np.array([(read(-h*w), read(h*w)) for w in rays], float)
    if late.shape!=(2, 2) or not np.isfinite(late).all():
        raise ValueError('bad verification reports')
    t, m, gain = check(*late.T, h, delta)
    i = int(m[1]>m[0])
    return Result(t[i]*rays[i], 2*n+4, float(m[i]), float(gain[i]), bool(i))
