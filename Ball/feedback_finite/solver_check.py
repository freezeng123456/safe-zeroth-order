"""Deterministic implementation checks, not estimates of worst expected risk.

From this directory run python3 solver_check.py with assertions enabled.
All clean evaluations of anchors occur offline, after the returned decision.
Each noise row pairs separate runs with the same seed. The guarded replay
must pay the same budget, visit identical sites and keep every anchor.
"""
from math import sqrt

import numpy as np

import noise
import safe
from solver import _frame, solve_noise, solve_safe


def check_orientation():
    # A library QR may choose signs depending on the input. Positive R diagonal
    # is essential when an individual column, not just its span, is queried.
    used = np.eye(24)[:, :5]
    a = _frame(np.random.default_rng(19), used, 7)
    raw = np.random.default_rng(19).standard_normal(a.shape)
    r = a.T @ raw
    assert np.all(r.diagonal() > 0)
    assert np.max(np.abs(np.tril(r, -1))) < 1e-13


def audit(result, sites, reports, shortened):
    """Reconstruct the steps from the sites alone, including the tilt inverse."""
    d = result.x.size
    assert result.calls == len(reports) == d//2
    assert np.max(np.linalg.norm(sites, axis=1)) <= 1.
    assert np.min(np.linalg.norm(sites, axis=1)) > 0.
    assert np.max(np.linalg.norm(result.anchors, axis=1)) <= .99+1e-14
    assert not result.anchors[0].any()
    np.testing.assert_array_equal(result.x, result.anchors[-1])
    if shortened:
        blocks = [(b, float(beta), sqrt(4*k*result.c_star/135)) for b, beta, k
                  in zip(safe.CALLS, safe.BETAS, (2, 1, 1, 1, 1))]
        h2 = 1/blocks[0][0]
    else:
        _, _, _, c, h2, steps = noise.plan(d)
        assert result.c_star == float(c)
        blocks = [(b, float(beta), float(t)*sqrt(c)) for b, beta, t in steps]
    assert len(result.anchors) == len(blocks)+1
    i, retained, cross = 0, [], 0.
    estimate_sq = 0.
    for j, (b, beta, eta) in enumerate(blocks):
        z = result.anchors[j]
        a = sites[i:i+b]  # reuse the recorded rows as normalized directions
        a -= z
        a /= eta
        gram = a @ a.T
        off = (b*float(h2)-1)/(b-1) if j == 0 else 0.
        np.testing.assert_allclose(gram, (1-off)*np.eye(b)+off, atol=1e-10, rtol=0)
        y = reports[i:i+b]
        if j == 0:
            # For directions A M, the dual frame is (A M)(M^2)^(-1).
            coeff = np.linalg.solve(gram, y-1.25*eta**2)
        else:
            cross = max(cross, np.max(np.abs(sites[:i] @ a.T)))
            if j > 1:
                retained.append(np.linalg.norm(a @ last_mean)**2)
            last_mean = a.sum(axis=0)/sqrt(b)
            a -= a.mean(axis=0)  # future blocks must avoid just this centered span
            coeff = y-y.mean()
        g = -(a.T @ coeff)/(4*eta)
        estimate_sq += g @ g
        if shortened:
            n = np.linalg.norm(g)
            if n:
                g *= max(0., n-3*sqrt(b)*eta/8)/n
        x = z+beta*g
        if np.linalg.norm(x) > .99:
            x *= .99/np.linalg.norm(x)
        np.testing.assert_allclose(x, result.anchors[j+1], atol=2e-10, rtol=0)
        i += b
    assert i == d//2 and result.rank == i-len(blocks)+1
    np.testing.assert_allclose(estimate_sq, result.estimate_sq, atol=1e-12, rtol=1e-9)
    assert cross < 1e-10 and min(retained) > 1e-3
    return cross, min(retained)


def replay(result, sites, replies, seed):
    d = result.x.size
    count = 0

    def read(x):
        nonlocal count
        assert np.array_equal(x, sites[count])
        count += 1
        return replies[count-1]

    protected = solve_noise(read, d, seed=seed, guard=True)
    assert count == protected.calls == result.calls
    assert protected.rank == result.rank and protected.estimate_sq == result.estimate_sq
    np.testing.assert_array_equal(protected.anchors, result.anchors)
    assert protected.rejected == (result.estimate_sq < {2048: .012, 4096: .115}[d]**2)
    np.testing.assert_array_equal(protected.x, np.zeros(d) if protected.rejected else result.x)
    return protected


def check(shortened, d, c_star, radius, errors, seed):
    # Fixed separable C1 squared hinges with curvature in [1,4].
    # At an optimal start use curvature 4 everywhere to stress the shrinkage.
    u = np.sin(np.arange(d)+1.)
    u *= radius/np.linalg.norm(u)
    lam = np.linspace(1., 4., d) if radius else np.full(d, 4.)

    def gap(x):
        v = x-u
        return .5*(lam @ (v*v) + (4-lam) @ np.maximum(v, 0.)**2)

    start = gap(0.)
    delta = c_star/sqrt(d) if errors else 0.
    first = safe.CALLS[0] if shortened else noise.PLANS[d][0][0]
    sites = np.empty((d//2, d))
    replies = np.empty(d//2)
    count = 0

    def read(x):
        nonlocal count
        assert x.shape == (d,) and count < d//2
        # f(0)=delta. Use full adverse signs to suppress the signal along u.
        # At u=0 maximize first-block bias, then alternate the signs.
        sign = (1 if u @ x >= 0 else -1) if radius else (1 if count < first or count%2 else -1)
        y = gap(x)-start + delta + sign*delta
        sites[count], replies[count] = x, y
        count += 1
        return y

    result = (solve_safe(read, c_star=c_star, seed=seed) if shortened
              else solve_noise(read, d, seed=seed))
    assert count == result.calls == d//2 and result.c_star == c_star
    assert not result.rejected
    protected = result if shortened else replay(result, sites, replies, seed)
    cross, reuse = audit(result, sites, replies, shortened)
    gaps = np.array([gap(z) for z in result.anchors])
    worst = np.max(np.diff(gaps))
    assert gap(protected.x) <= start
    if shortened:
        assert worst <= 0
        if not radius:
            assert not result.anchors.any()
    else:
        assert protected.rejected == (radius < .1)  # on these fixtures
    if radius >= .1 or shortened and radius:
        assert gaps[-1] < gaps[0]
    elif not shortened and not radius and not errors:
        # For f(x)=2||x||², the first tilt's bias remains after centering.
        _, _, _, c, h2, schedule = noise.plan(d)
        _, beta, t = schedule[0]
        expected = float(9*beta**2*t**2*c/(128*h2))
        np.testing.assert_allclose(gaps[-1], expected, rtol=1e-11, atol=0.)
        assert gaps[-1] > 0
    print(f"{'safe' if shortened else 'noise':5} {d} {c_star:g} {radius:g} "
          f"{'signs' if errors else 'exact':5} {seed} {count} {result.rank} "
          f"{start:.8g} {gaps[-1]:.8g} {gap(protected.x):.8g} "
          f"{sqrt(result.estimate_sq):.5g} {int(protected.rejected)} "
          f"{worst:+.5g} {cross:.2g} {reuse:.4g}")


if __name__ == "__main__":
    check_orientation()
    print("method d c_star radius error seed calls_per_run rank gap_start gap_candidate "
          "gap_protected G rejected max_step_increase max_measured_overlap min_reused_mean_energy")
    check(False, 2048, 1.12e-6, .99, True, 101)
    check(False, 4096, 5.9e-5, .99, True, 102)
    check(False, 2048, 1.12e-6, 0., False, 103)
    check(False, 2048, 1.12e-6, .006, True, 109)
    check(False, 4096, 5.9e-5, .01, True, 110)
    check(True, 2048, 1e-8, .99, True, 104)
    check(True, 2048, 1e-8, .001, True, 105)
    check(True, 2048, 1e-8, 0., True, 106)
    check(True, 2048, 1e-10, .99, False, 107)
    check(True, 2048, 1e-10, .0001, True, 108)
