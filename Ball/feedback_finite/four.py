"""Safe four-batch method at d=1536. Run with assertions enabled.

python3 four.py                   rational proof checks, standard library
python3 four.py --trajectories    also run the NumPy implementation checks
"""
from fractions import Fraction as F
from math import sqrt
from pathlib import Path
import sys

import safe
from cap_check import certificate as cap_certificate
import truncated


D, B = 1536, 192
RANKS = (B, B-1, B-1, B-1)
RHOS = tuple(F(r, D-sum(RANKS[:j])) for j, r in enumerate(RANKS))
BETAS = tuple(map(F, ('1.216644508995314', '1.180690595648017',
                      '1.135376729080111', '1.076975732541028')))
# Design scale -> (Young parameter, strict upper bound in objective units).
DESIGNS = {1e-12: (F('.00005'), F('1.029794')),
           1e-9: (F('.0015'), F('1.029864'))}


def eta2(j, c_star):
    return (8 if j == 0 else 4)*c_star/117


def solve_four(read, *, c_star=1e-9, seed=None):
    """Use the solver.solve_safe interface and return solver.Result.

    The free report at zero is already zero. Use seed=None for private draws.
    Choose either design for exact data. The smaller one gives a tighter bound.
    """
    from solver import _solve
    if c_star not in DESIGNS:
        raise ValueError('c_star must be 1e-12 or 1e-9')
    blocks = [(B, float(beta), sqrt(eta2(j, c_star))) for j, beta in enumerate(BETAS)]
    return _solve(read, D, blocks, c_star, None, seed)


def check_schedule():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        from extrapolate_check import certified_block
    finally:
        sys.path.pop(0)
    assert D == truncated.d and D//2 == truncated.k == B*len(BETAS)
    assert D >= 128 and 39**2 < D and sum(RANKS) == 765
    assert len(RANKS) == len(BETAS) == 4 and safe.RADIUS == F('.99')
    S = F(0)
    for j in reversed(range(4)):
        assert B <= D-sum(RANKS[:j])
        S, beta, _ = certified_block(RHOS[j], S)
        assert beta == BETAS[j] and 2 + 1/safe.RADIUS**2 < 4/beta
    print(f'clean limiting bound before cap {float(2*(1-S)):.15f}')


def certificate(c_star, gamma):
    """Use the actual rounded steps in the perturbed recursion."""
    assert c_star > 0 and gamma > 0
    S, mass, cost = F(0), F(1), F(0)
    L = 1+gamma
    for j in reversed(range(4)):
        rho, beta = RHOS[j], BETAS[j]
        kappa = 2 if j == 0 else 1
        t = eta2(j, c_star)
        assert 0 < t <= 1-safe.RADIUS**2 and 3*t/4 == kappa*c_star/39
        H = 4*F(9, 64)*B*t
        assert H == kappa*B*c_star/52
        q, delta = rho+(1-rho)*S, beta-1
        lam = L*rho*delta*beta/(q+L*rho*delta)
        assert 0 < lam < 1 and L*rho*delta*(beta-lam) == q*lam
        assert L*rho*(beta-lam)**2-q*lam**2-F(4, 3)*lam*(2-lam) <= 0
        S = q-L*rho*delta**2
        assert 0 <= S <= F(1, 2)
        cost += 2*(1+1/gamma)*beta**2*H
        mass *= 1-lam
    assert 1-mass < F('.28')
    return 2*(1-S)+safe.CAP+cost, 1-mass, cost


def trajectory(c_star, radius, noisy, seed):
    """Offline audit of a fixed squared-hinge objective and causal errors."""
    import numpy as np
    u = np.sin(np.arange(D)+1.)
    u *= radius/np.linalg.norm(u)
    curvature = np.linspace(1., 4., D) if radius else np.full(D, 4.)

    def gap(x):
        v = x-u
        return .5*(curvature @ (v*v)+(4-curvature) @ np.maximum(v, 0.)**2)

    start, amp = gap(0.), c_star/sqrt(D) if noisy else 0.
    sites = []

    def read(x):
        assert x.shape == (D,) and len(sites) < D//2
        # The clean value at zero is amp, canceled by the initial error.
        # At an optimal start maximize the initial bias, then alternate signs.
        if radius:
            sign = 1 if (x-(sites[-1] if sites else 0.)) @ u >= 0 else -1
        else:
            sign = 1 if len(sites) < B or len(sites) % 2 else -1
        sites.append(x.copy())
        return gap(x)-start+amp+sign*amp

    result = solve_four(read, c_star=c_star, seed=seed)
    assert len(sites) == result.calls == 768 and result.rank == 765
    assert result.c_star == c_star and not result.rejected
    assert result.anchors.shape == (5, D) and not result.anchors[0].any()
    assert np.max(np.linalg.norm(result.anchors, axis=1)) <= .99+1e-14
    np.testing.assert_array_equal(result.x, result.anchors[-1])
    sites = np.asarray(sites)
    norms = np.linalg.norm(sites, axis=1)
    assert 0 < min(norms) <= max(norms) <= 1.
    for j in range(4):
        offsets = sites[j*B:(j+1)*B]-result.anchors[j]
        np.testing.assert_allclose(np.linalg.norm(offsets, axis=1),
                                   sqrt(eta2(j, c_star)), rtol=1e-9, atol=0.)
    gaps = np.array([gap(z) for z in result.anchors])
    assert np.max(np.diff(gaps)) <= 0
    if radius >= .1:
        assert gaps[-1] < start
    else:
        # These two fixtures stall under shrinkage, even the nonoptimal one.
        assert not result.anchors.any()
    print(f'c* {c_star:g} {"noisy" if noisy else "exact"} seed {seed} '
          f'radius {radius:g} calls {result.calls} rank {result.rank} '
          f'max_site_norm {max(norms):.9g} gaps', *(f'{g:.9g}' for g in gaps))


if __name__ == '__main__':
    check_schedule()
    cap_certificate(safe.RADIUS, F('.903'), safe.CAP)
    lower = truncated.certificate()['gap']
    assert lower > F('1.02991')
    print(f'fixed lower {float(lower):.12f} > 1.02991')
    for scale, (gamma, target) in DESIGNS.items():
        gap, weight, cost = certificate(F(str(scale)), gamma)
        assert gap < target < lower
        print(f'c <= {scale:g}  weight {float(weight):.9f}  '
              f'error cost {float(cost):.12g}  gap {float(gap):.12f} < {float(target)}')
    if '--trajectories' in sys.argv:
        trajectory(1e-12, .99, False, 1536)
        trajectory(1e-9, .99, True, 1536)
        trajectory(1e-9, .0001, True, 1537)
        trajectory(1e-9, 0., True, 1538)
