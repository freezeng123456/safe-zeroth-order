"""Frozen statistical obstruction for a symmetric 62-reading simplex pilot."""
import math
import platform

import numpy as np


D = .02592
d, m = 128, 62
s = np.sqrt(2 * D)
b = .25
a = np.sqrt(1 - b*b)
sigma = .02 / np.sqrt(d)
mu = 1.5 * (.16*a*np.sqrt(111/128) - b*s)**2
K = .6 * np.sqrt(m/(m-1))


def haar(n, rng):
    # q contains the simplex projections on the t and w coordinates.
    q, r = np.linalg.qr(rng.normal(size=(n, d, 17)), mode="reduced")
    q = q[:, :m, :] * np.sign(r.diagonal(axis1=1, axis2=2))[:, None, :]
    q -= q.mean(axis=1, keepdims=True)
    q *= np.sqrt(m/(m-1))
    t = q[:, :, 0]
    rad = np.sqrt(1 - (q*q).sum(axis=2))
    h, k = a*rad + b*t, a*t - b*rad
    error = sigma*np.sign((.04 - .16*s)*t + 1.5*np.maximum(0, .16*h-b*s)**2 - mu)
    return (t, h, k, error), q


def unresolved(t, h, k, e, lo, hi, depth):
    # Above zero, the two hinge slopes need to be positive. This allows
    # monotone activity tests at endpoints, including in the apex regime.
    r, delta = (lo+hi)/2, (hi-lo)/2
    p = np.maximum(0, h*r-b*s)
    q = np.maximum(0, k*r-a*s)
    y = -s*r*t + 1.5*(p*p + q*q) + e
    y -= y.mean(axis=1, keepdims=True)
    w = -t - K*y / np.maximum(np.sqrt((y*y).sum(axis=1, keepdims=True)), 1.e-30)
    w -= w.mean(axis=1, keepdims=True)
    F = (w*y).sum(axis=1)
    Fp = (w*(-s*t + 3*(p*h+q*k))).sum(axis=1)
    test = np.where(w > 0, hi, lo)
    curvature = 1.5*(w*((h*h)*(test*h >= b*s)+(k*k)*(test*k >= a*s))).sum(axis=1)
    ub = F + delta*abs(Fp) + delta**2*np.maximum(curvature, 0)
    fail = ub >= -1e-10
    ids = np.flatnonzero(fail)
    if ids.size and depth > 0:
        args = t[fail], h[fail], k[fail], e[fail]
        fail[ids] = (unresolved(*args, lo, r, depth-1)
                     | unresolved(*args, r, hi, depth-1))
    return fail


def terminal(args, q):
    t, h, k, e = args
    r = .16
    p = np.maximum(0, h*r-b*s)
    y = -s*r*t + 1.5*p*p + e  # k*r-a*s is negative at this radius
    y -= y.mean(axis=1, keepdims=True)
    proj = -np.einsum("bi,bij->bj", y, q) / np.sqrt((m/(m-1))*(y*y).sum(axis=1, keepdims=True))
    cosine = proj[:, 0]
    rad = np.sqrt(1-(proj*proj).sum(axis=1))

    def value(length):
        tx = length*cosine
        zx = abs(length)*rad
        d2 = (np.maximum(0, a*zx + b*(tx-s))**2
              + np.maximum(0, a*(tx-s) - b*zx)**2)
        return .5*length**2 - s*tx + 1.5*d2

    g, A, B = s/1.0001, .2, .3125
    ym, yp = value(-A*g)-sigma, value(B*g)+sigma
    step = g*np.clip((ym-yp-2*sigma-g*g*(2*A*A-.5*B*B))/(2*g*g*(A+B)), 0, .1)
    gain = -value(step)
    return np.column_stack([cosine, step, gain])


def binom_cdf(k, n, p):
    term = (1-p)**n
    total = term
    for i in range(1, k+1):
        term *= ((n+1-i)/i)*p/(1-p)
        total += term
    return total


def upper(k, n, alpha):
    lo, hi = 0., 1.
    for _ in range(70):
        x = (lo+hi)/2
        if binom_cdf(k, n, x) >= alpha:
            lo = x
        else:
            hi = x
    return hi


def main():
    print("Python", platform.python_version(), "NumPy", np.__version__)
    rng = np.random.default_rng(271828)
    n, batch = 40000, 500
    count, stats = 0, []
    for j in range(n//batch):
        args, q = haar(batch, rng)
        fails = np.zeros(batch, dtype=bool)
        for lo, hi in [(0,.05), (.05,.1), (.1,.2), (.2,.4), (.4,1.)]:
            fails |= unresolved(*args, lo, hi, 9)
        count += int(fails.sum())
        stats.append(terminal(args, q))
        if (j+1) % 20 == 0:
            print("draws, unresolved", (j+1)*batch, count, flush=True)
    for alpha in (.05, .001, 1.e-6):
        print("alpha, upper", alpha, upper(count, n, alpha))
    print("null cdf", binom_cdf(count, n, .00043))
    out = np.vstack(stats)
    cosine, step, gain = out.T
    print("r=.16 hits", np.sum(cosine >= .6))
    print("r=.16 steps, regressions", np.sum(step>0), np.sum(gain<0))
    print("r=.16 mean gain, standard error", gain.mean(), gain.std(ddof=1)/math.sqrt(n))
    print("r=.16 mean gap", D-gain.mean())
    print("percentile, cosine, step, gain")
    for quantile in (0, .01, .05, .5, .95, .99, .99957, 1):
        print(quantile, *np.quantile(out, quantile, axis=0))


if __name__ == "__main__":
    main()
