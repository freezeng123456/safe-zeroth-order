"""Dense NumPy implementations of noise.md, reserve.md and safe.md.

Run from this directory. For example, solve_safe(read).x returns the final
point. The free report at zero is already 0. The solver calls read(x) exactly
d//2 times, each time on a new float64 vector, and expects a finite scalar.

The clean 1-strongly convex, 4-smooth objective has a minimizer in the unit
ball and is fixed before the private draws. Its value at zero and each
causal reporting error have magnitude at most c_star/sqrt(d). Do not share
the seed, random state, or future queries with the oracle. Use seed=None for
fresh randomness, integer seeds only for replay. NumPy's PRNG is for numerical
work. The certificates assume ideal private randomness and real arithmetic.
Floating-point error, including cancellation in the oracle, is unbudgeted.
"""
from math import sqrt
from typing import NamedTuple

import numpy as np
import noise
import reserve
import safe


class Result(NamedTuple):
    x: np.ndarray
    anchors: np.ndarray  # zero and all proposals after clipping, before any final guard
    calls: int
    rank: int
    c_star: float
    estimate_sq: float  # sum of squared raw estimates before shortening or scaling
    rejected: bool


def solve_noise(read, d=2048, *, seed=None, guard=False):
    """Tilted first frame. Valid up to c=1.12e-6 at 2048 or 5.9e-5 at 4096.

    guard=True protects the final output relative to zero. The entire probe
    path is unchanged. On rejection x is zero and anchors[-1] is the candidate.
    Intermediate anchors can increase the objective with either setting.
    """
    if d not in noise.PLANS:
        raise ValueError("d must be 2048 or 4096")
    _, _, _, c, h2, schedule = noise.plan(d)
    blocks = [(b, float(beta), float(t)*sqrt(c)) for b, beta, t in schedule]
    result = _solve(read, d, blocks, float(c), float(h2), seed)
    if guard and result.estimate_sq < float(reserve.DESIGNS[d][0])**2:
        return result._replace(x=np.zeros(d), rejected=True)
    return result


def solve_safe(read, *, c_star=1e-8, seed=None):
    """Shortened steps at d=2048. Choose either design even for exact data."""
    if c_star not in (1e-10, 1e-8):
        raise ValueError("c_star must be 1e-10 or 1e-8")
    blocks = [(b, float(beta), sqrt((8 if j == 0 else 4)*c_star/135))
              for j, (b, beta) in enumerate(zip(safe.CALLS, safe.BETAS))]
    return _solve(read, 2048, blocks, c_star, None, seed)


def _frame(rng, used, b):
    """Conditional Haar frame in the orthogonal complement of used."""
    g = rng.standard_normal((used.shape[0], b))
    if used.shape[1]:
        for _ in range(2):  # reproject to reduce roundoff
            g -= used @ (used.T @ g)
    a, r = np.linalg.qr(g, mode="reduced")
    a *= np.where(r.diagonal() < 0, -1., 1.)
    return a


def _solve(read, d, blocks, c_star, tilt_sq, seed):
    rng = np.random.default_rng(seed)
    anchors = np.zeros((len(blocks)+1, d))
    used = np.empty((d, d//2-len(blocks)+1), order="F")
    calls = rank = 0
    estimate_sq = 0.
    for j, (b, beta, eta) in enumerate(blocks):
        z = anchors[j]
        a = _frame(rng, used[:, :rank], b)
        tilted = j == 0 and tilt_sq is not None
        if tilted:
            transverse = sqrt(b*(1-tilt_sq)/(b-1))
            common = sqrt(b*tilt_sq)
            directions = transverse*a + (common-transverse)*a.mean(axis=1, keepdims=True)
        else:
            directions = a
        y = np.empty(b)
        for i, direction in enumerate(directions.T):
            y[i] = read(z + eta*direction)
            calls += 1
            if not np.isfinite(y[i]):
                raise ValueError("read must return a finite scalar")

        if j == 0:
            y -= 1.25*eta**2
            if tilted:  # invert the tilt on its two eigenspaces
                mu = y.mean()
                y = (y-mu)/transverse + mu/common
            measured = a
        else:
            # Centering removes both the unknown anchor and the Taylor offset.
            y -= y[0]
            y -= y.mean()
            # Reflect the last coordinate to the normalized all-ones vector.
            # Retain only the other b-1 columns in used. The old mean
            # direction remains available to the next fresh frame.
            t = np.full(b, 1/sqrt(b))
            t[-1] -= 1
            t /= np.linalg.norm(t)
            measured = a[:, :-1] - 2*np.outer(a @ t, t[:-1])
        used[:, rank:rank+measured.shape[1]] = measured
        rank += measured.shape[1]

        g = -(a @ y)/(4*eta)
        estimate_sq += float(g @ g)
        if tilt_sq is None:
            error = 3*sqrt(b)*eta/8
            norm = np.linalg.norm(g)
            g *= 1-error/norm if norm > error else 0.
        proposal = z + beta*g
        anchors[j+1] = proposal / max(1., np.linalg.norm(proposal)/float(safe.RADIUS))
    return Result(anchors[-1].copy(), anchors, calls, rank, c_star, estimate_sq, False)
