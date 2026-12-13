"""Independent targeted tests of calibrate.py. Run with python -B line_audit.py."""
import numpy as np
from scipy.optimize import linprog
from calibrate import calibrate, frame_op, pilot, safe_radius, solve, tilt


def worst_grid(t, r, y, G, E, delta):
    """LP over initial negative slopes and cellwise curvatures.
    All selected cases admit exact extremizers on this partition.
    """
    edges = np.unique(np.r_[0., .125, .25, .375, r, t, 1.])
    def coeff(s):
        return np.r_[-s, -.5*np.diff(np.maximum(0.,s-edges)**2)]
    b = [y + 2*delta, -y + 2*delta]
    A = np.array([coeff(r), -coeff(r)])
    bounds = [(max(-4.,G-E), min(4.,G+E))] + [(1.,4.)]*(len(edges)-1)
    q = linprog(-coeff(t), A, b, bounds=bounds, method="highs")
    assert q.success
    return -q.fun


def scalar():
    # Each row gives r,y,G,E,delta. G and E here need not come from a pilot.
    cases = {
        'zero slope': (.5,.125,.25,.25,0.),
        'before first switch': (.5,.28125,.375,.125,0.),
        'after first switch': (.5,.0078125,.625,.125,.015625),
        'zero at trial': (.5,0.,1.,.25,0.),
        'late switch': (.5,-.28125,.875,.125,0.),
        'middle slope': (.5,-.125,1.25,.25,0.),
        'slack upper value': (.5,-.25,1.625,.125,.0625),
        'sphere truncation': (.5,-1.,3.,.5,0.),
    }
    caps = safe_radius(*np.array(list(cases.values())).T)
    for (label,args), cap in zip(cases.items(),caps):
        assert np.isfinite(cap) and 0 <= cap <= 1.
        at = worst_grid(cap,*args)
        assert at <= 1e-10 and (cap == 1. or at >= -1e-10)
        outside = None
        if cap < 1.:
            outside = worst_grid(cap+1e-3,*args)
            assert outside > 1e-8
        print(f'{label:22} cap={cap:.10g}  F(cap)={at:.3g}  F(cap+.001)={outside}')
    assert calibrate(0.,0.,0.,1.,.1)[0]==0.


def threshold():
    r = .375
    boundary = (5.-np.sqrt(24.))/2
    for e in (boundary-1e-5,boundary+1e-5):
        _,wish,cap = calibrate(r,-1.5*r*r,2*r,e*r,0.)
        F = r*r*(-.5-e+np.sqrt(6*e))
        assert wish==2*r
        assert (cap<wish)==(F>0.)==(e>boundary)
        print(f'e={e:.8g}  cap={cap:.9g}  wish={wish:.6g}  witness change={F:.6g}')


def pilots():
    # Distinct exact/noisy cases with correlated site errors. Sharp upper/lower
    # Taylor remainder plus a midpoint transition across the coordinate origin.
    d = 128
    k = d//2
    z = np.linspace(-1.,1.,d)
    z *= .7/np.linalg.norm(z)
    a = np.where(z>0.,4.,1.)*z
    for c in (0.,.02):
        h = .1 if c else 1.e-6
        delta = c/np.sqrt(d)
        def F(x):
            return .5*x@x + 1.5*np.maximum(0.,x)@np.maximum(0.,x) - a@x
        def report(x):
            return F(x) + delta*(1. + np.sign(np.sum(x)))
        # True objective is F + delta, and the free error is -delta.
        V = np.eye(d,k-1)
        A = frame_op(V,tilt(k-1,c>0.))
        assert np.max(abs(np.linalg.norm(A,axis=0)-1.))<1.e-13
        y = np.array([report(h*q) for q in A.T])
        v,G,E = pilot(y,h,delta)
        assert abs(G-a@(V@v)) <= E+1.e-12
        calls=[]
        def read(x):
            calls.append(x.copy())
            return report(x)
        ans = solve(read,d,c,seed=703)
        assert len(calls)==ans.calls==k
        assert max(map(np.linalg.norm,calls+[ans.x]))<=1.+1.e-13
        assert F(ans.x)<=1.e-13
        assert F(calls[-1]*ans.cap/ans.trial)<=1.e-13
        opt = solve(lambda x:.5*x@x - 2*delta, d,c,seed=0)
        assert np.linalg.norm(opt.x)<1.e-13
        print(f'c={c:g}  paid={len(calls)}  clean change={F(ans.x):.9g}  optimum step norm={np.linalg.norm(opt.x):.3g}')


if __name__=='__main__':
    scalar()
    threshold()
    pilots()
