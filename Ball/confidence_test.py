"""Deterministic geometry and certificate checks. No Monte Carlo tail estimates."""
from math import inf, isclose, log, sqrt

import numpy as np

from confidence import confidence, plan, _step


def check_support():
    # Each row realizes both sharp lower supports, then takes the worst
    # smoothness curvature 4 along the step. No assumption of independence.
    h, beta, err = .4, 1.2, .025
    for v in (np.array([1., -1., 0., 0.]), np.array([1., -1., 1., -1.])):
        v = v/np.linalg.norm(v)
        weight = np.linalg.norm(v, 1)
        for curvature in (.03125, .15):
            clean = min(curvature, 3*h*weight/16)
            radius = clean + err*weight
            for t in (0., .5*radius, radius, 1.5*radius, 3*radius, 1.1):
                z = t*v
                actual = _step(z, h, beta, curvature, err)
                want = min(1., beta*t, 2*max(0., t-radius))
                assert np.allclose(actual, want*v, rtol=0, atol=2e-15)
                a = z-clean*v-err*np.sign(v)
                excess = 2*(actual@actual)-4*(actual@a)
                assert excess <= 2e-15
                if t == 1.5*radius:
                    # The guard binds, and any longer step can increase f.
                    assert abs(excess) < 2e-15
                    longer = actual + 1e-5*v
                    assert 2*(longer@longer)-4*(longer@a) > 0
                lost = min(1., beta*t)-want
                assert lost <= beta*radius+1e-15
                assert lost*t <= radius**2/(2-beta)+1e-15
    print('Directional supports, length caps and worst-curvature equality checked.')


def check_geometry():
    for d, c, ell, centered in [(2, 0., inf, False), (3, .01, 2., False),
                                 (16, 1e-7, 3., False), (65, .003, 7., True),
                                 (64, .01, inf, True), (128, .01, 6., True)]:
        policy = plan(d, c, ell)
        assert policy.centered == centered
        k, h, delta = d//2, policy.h, c/sqrt(d)
        # A piecewise quadratic C^1 objective with curvature between 1 and 4.
        u = np.linspace(-1., 1., d)
        u /= np.linalg.norm(u)

        def value(x):
            w = x-u
            return .5*(w@w) + 1.5*np.maximum(w, 0.)@np.maximum(w, 0.)

        start = value(np.zeros(d))
        g = (u-3*np.maximum(-u, 0.))/4
        outputs = []
        for offset in (-delta, delta):
            sites, reports = [], []

            def read(x):
                # The error reacts to the site and the call count.
                e = delta*(1 if (x@u > 0) == (len(sites)%2 == 0) else -1)
                y = value(x)-start+offset+e
                sites.append(x.copy())
                reports.append(y)
                return y

            x = confidence(read, d, c, ell, rng=np.random.default_rng(223))
            outputs.append(x)
            assert len(sites) == k
            Q = np.stack(sites, axis=1)/h
            assert h <= 1 and np.allclose(Q.T@Q, np.eye(k), atol=2e-14)
            assert np.linalg.norm(x) <= 1+2e-14
            C = np.eye(k)-np.ones((k, k))/k if centered else np.eye(k)
            P = Q@C@Q.T
            assert np.linalg.norm(P@x-x) <= 2e-14
            assert np.linalg.matrix_rank(P, tol=1e-11) == k-int(centered)
            clean = np.array([value(site)-start for site in sites])
            remainder = C@((1.25*h*h-clean)/(4*h)-Q.T@g)
            assert np.linalg.norm(remainder) <= policy.curvature+1e-11
            z = C@((1.25*h*h-np.array(reports))/(4*h))
            assert np.linalg.norm(z-C@Q.T@g) <= policy.radius+1e-11
            assert value(x) <= start+1e-11
        if centered:
            assert np.allclose(*outputs, rtol=0, atol=1e-13)
    print('Budget, frame, rank, offset cancellation and safe steps checked.')


def check_certificates():
    for d, c, ell, ceiling in [(1000, 1e-4, 10000, 1.054),
                               (262144, 1e-4, 26214400, 1.04816),
                               (2**40, 1e-4, 100*2**40, 1.04814),
                               (2**32, 1e-6, 10**6*2**32, 1.04323)]:
        policy = plan(d, c, ell)
        assert policy.centered and policy.split
        k, h = d//2, policy.h
        s = (k-1)/d
        t = policy.beta-1
        assert isclose(4*t*(2-t)/3, s*(1-t**2))
        base = 2*(1-s*(1-t**2))
        tau = 1-sqrt(3*(2-base)/8)
        noise = c*sqrt(k/d)/(4*h)
        D = (3*h/8)*sqrt(k/(d-1))+noise

        def radius(level):
            return D + (3*h/8)*sqrt(8*level/(d-2))

        assert isclose(policy.rms, D) and isclose(policy.radius, radius(ell))
        assert radius(ell)/(1-policy.beta/2)+radius(log(d)) <= (
                tau*sqrt(s-sqrt(log(d)/d)))
        small = base+4*policy.beta*(tau*sqrt(s)*D+D**2)
        large = base+4*policy.beta*(.75-t)*sqrt(s)*D+2*(policy.beta*D)**2+4/d
        assert isclose(max(small, large), policy.gap)
        assert policy.gap < ceiling
        print(f'd={d} c={c:g} log(1/p)={ell} h={h:.8g} '
              f'R={policy.radius:.8g} D={D:.8g} gap<={policy.gap:.10f} (rounded)')
    # At the critical scale take B/h = 2 rho. Test the endpoint analytically.
    rho = .006
    assert 3/32+1.4*2*rho < .4**2/sqrt(2)
    assert 8*1.2*.55/sqrt(2) < 3.734
    assert 8*1.2*.4/sqrt(2) + (19.2-11.52)*rho < 3.734
    assert 1.04+3.734*.001+11.52*.001**2 < 1.04375
    print('Critical confidence inequalities checked.')


if __name__ == '__main__':
    check_support()
    check_geometry()
    check_certificates()
