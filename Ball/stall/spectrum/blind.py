"""Independent spectra and smooth shapes. Run this file to check the identities.

For w=S.T@x with S.T@S=I, split x into S@w and its perpendicular part.
The objective is beta/2 times the squared norm of that perpendicular part
plus F(w)-<grad F(s),w>. Each F(0)=0. The active Hessian is that of F.
The other eigenvalues are beta, so strong convexity gives the unique
minimizer S@s. Only the linear tilt changes with gap within each family.
On a unit ray v the gap G(t)=<tv,grad F(tv)>-F(tv) has derivative
t <v,H(tv)v> in [t,4t]. Thus the root is unique and t <= sqrt(2*gap).

All methods below take active coordinates only. grad returns grad phi.
No particular embedding S, query radius or dimension-specific seed is needed.
"""
import numpy as np


def _dot(u, v):
    return np.sum(u * v, axis=-1)


class _Profile:
    def _init_ray(self, v, gap):
        self.q = len(v)
        v = v / np.linalg.norm(v)
        lo, hi = 0.0, 1.0
        for _ in range(56):
            t = (lo + hi) * 0.5
            w = t * v
            g = _dot(w, self._grad0(w)) - self._value0(w)
            if g < gap:
                lo = t
            else:
                hi = t
        self.star = hi * v
        self._tilt = self._grad0(self.star)

    def phi(self, w):
        w = np.asarray(w, dtype=float)
        return self._value0(w) - _dot(w, self._tilt + (0.5*self.beta)*w)

    def grad(self, w):
        w = np.asarray(w, dtype=float)
        return self._grad0(w) - self._tilt - self.beta*w


class _Spectrum(_Profile):
    """Interlaced eigenvalues. The ray can favor either end of the spectrum."""
    def __init__(self, name, q, beta, levels, power, gap):
        self.name, self.q, self.beta = name, q, beta
        self._a = np.resize(np.asarray(levels, dtype=float), q)
        j = np.arange(q)
        v = self._a**power * (1 + 0.3*np.cos(2.4*j))
        self.star = v * np.sqrt(2*gap / _dot(v, self._a*v))
        self._tilt = self._a*self.star
        self._delta = self._a-beta

    def phi(self, w):
        w = np.asarray(w, dtype=float)
        return _dot(w, (0.5*self._delta)*w - self._tilt)

    def grad(self, w):
        return self._delta*np.asarray(w, dtype=float) - self._tilt


class _SoftBands(_Profile):
    """Separable even terms plus an asymmetric term across all bands.

    With h_i=hypot(r_i,w_i), the even part has second derivatives
    a_i+m_i*(r_i/h_i)^3 in [1.2,3.75]. The term .03*(z-sin z) with
    z=<v,w>/.4 adds .1875 sin(z) vv.T. Hence all active eigenvalues
    lie in [1.0125,3.9375]. Only this term survives symmetrizing the
    gradient and subtracting its value at 0. The difference has norm
    .075*(1-cos z) <= .234375*||w||^2 <= .234375*||x||^2 globally.
    """
    name = "soft_bands"
    beta = 1.625

    def __init__(self, q, gap):
        self._a = np.resize([1.20, 1.60, 2.20, 3.20], q)
        self._m = np.resize([2.45, 1.97, 1.48, 0.55], q)
        self._r = np.resize([0.075, 0.12, 0.18, 0.24], q)/np.sqrt(q)
        v = 1 + 0.45*np.sin(1.7*np.arange(q))
        self._v = v / np.linalg.norm(v)
        self._init_ray(v, gap)

    def _value0(self, w):
        h = np.sqrt(self._r**2 + w*w)
        z = 2.5*_dot(self._v, w)
        # r*(h-r) = r*w^2/(h+r), including an exact zero at the origin.
        return _dot(w*w, 0.5*self._a + self._m*self._r/(h+self._r)) + 0.03*(z-np.sin(z))

    def _grad0(self, w):
        h = np.sqrt(self._r**2 + w*w)
        z = 2.5*_dot(self._v, w)
        return (self._a + self._m*self._r/h)*w + (0.075*(1-np.cos(z)))[..., None]*self._v


class _Bend(_Profile):
    """A steep smooth change of curvature with most of s on the softer side.

    F_i(t)=1.25*t^2 + b_i*L_r(t), L_r(t)=t*(hypot(r,t)-r)/2.
    L_r''(t)=t*(3*r^2+2*t^2)/(2*hypot(r,t)^3) increases from -1 to 1
    since L_r'''=3*r^4/(2*hypot(r,t)^5)>0. This gives [1.01,3.99].
    Along the first axis the symmetric gradient residual divided by t^2
    tends to 3*b_1/(4*r_1), far above .25. The function is C-infinity.
    """
    name = "smooth_bend"
    beta = 3.25

    def __init__(self, q, gap):
        self._r = np.resize([0.023, 0.035, 0.048, 0.071], q)/np.sqrt(q)
        self._b = np.resize([1.49, 1.34, 1.23], q)
        j = np.arange(q)
        v = np.where(j % 5 == 4, 1., -1.)*(1 + 0.35*np.cos(2.3*j))
        self._init_ray(v, gap)

    def _value0(self, w):
        h = np.sqrt(self._r**2 + w*w)
        return _dot(w*w, 1.25 + 0.5*self._b*w/(h+self._r))

    def _grad0(self, w):
        h = np.sqrt(self._r**2 + w*w)
        return 2.5*w + (0.5*self._b*w*w)*(1/(h+self._r) + 1/h)


def families(d, gap):
    """Four deterministic profiles, in fixed order, for 0 < gap <= 1/2."""
    if d < 16 or not 0 < gap <= 0.5:
        raise ValueError("Use d >= 16 and 0 < gap <= 1/2.")
    return (
        _Spectrum("low_terraces", 5*d//8, 3.50,
                  [1., 1.25, 1.70, 2.25, 3.05, 4.], -1., gap),
        _Spectrum("high_terraces", d//2, 1.18,
                  [1., 1.67, 2.625, 3.55, 3.875, 4.], 0.5, gap),
        _SoftBands(3*d//8, gap),
        _Bend(2*d//3, gap),
    )


def _selftest():
    rng = np.random.default_rng(215923)
    for d in [64, 128, 192, 256]:
        for gap in [0.00162, 0.00648, 0.02592]:
            tests = families(d, gap)
            assert len({f.name for f in tests}) == 4
            for f in tests:
                q, s = f.q, f.star
                assert d/3 <= q <= 0.7*d and 1 <= f.beta <= 4
                assert s.shape == (q,) and np.linalg.norm(s) <= 1
                assert f.phi(np.zeros(q)) == 0
                np.testing.assert_allclose(f.beta*s+f.grad(s), 0, atol=2e-15)
                np.testing.assert_allclose(f.beta*_dot(s, s)/2 + f.phi(s), -gap,
                                           rtol=5e-15, atol=5e-18)
                w = rng.normal(size=(3, 7, q))
                w *= (np.linspace(.01, .34, 7)/np.linalg.norm(w, axis=-1))[..., None]
                u = rng.normal(size=w.shape)/np.sqrt(q)
                assert f.phi(w).shape == (3, 7) and f.grad(w).shape == w.shape
                h = 1e-6
                fd = (f.phi(w+h*u)-f.phi(w-h*u))/(2*h)
                np.testing.assert_allclose(fd, _dot(f.grad(w), u), atol=1e-10)
                sec = f.beta+_dot(f.grad(w+h*u)-f.grad(w-h*u), u)/(2*h*_dot(u,u))
                assert np.all((1-1e-8 <= sec) & (sec <= 4+1e-8))
                if isinstance(f, (_SoftBands, _Bend)):
                    axis = f._v if isinstance(f, _SoftBands) else np.eye(1, q)[0]
                    t = .01*axis
                    residual = (f.grad(t)+f.grad(-t))/2 - f.grad(np.zeros(q))
                    ratio = np.linalg.norm(residual)/_dot(t,t)
                    if isinstance(f, _SoftBands):
                        assert .23 < ratio <= .25
                    else:
                        assert ratio > .25
    print("All 48 profiles passed.")


if __name__ == "__main__":
    _selftest()
