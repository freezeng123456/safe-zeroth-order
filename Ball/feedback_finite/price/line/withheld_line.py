"""Five fixed shapes for an arbitrary orthonormal embedding S.

Use f(x) = beta * ||x||^2 / 2 + phi(S.T @ x).  The method grad returns
only grad phi.  The affine tilt sets grad f(S @ star) = 0 without changing
curvature.  The Hessian acts as beta I on the orthogonal complement of S.
The class docstrings bound its restriction to S, so each minimum is unique.

Changing radius changes only the affine tilt and the target location.
The nonlinear length scales, centers and all quadratic parts stay fixed.
"""
import numpy as np


class _Shape:
    def __init__(self, radius, direction):
        direction = np.asarray(direction, dtype=float)
        self.q = direction.size
        self.star = float(radius) * (direction / np.linalg.norm(direction))
        self._offset = self._h(np.zeros(self.q))
        self._tilt = self.beta * self.star + self._dh(self.star)

    def phi(self, w):
        w = np.asarray(w, dtype=float)
        return (self._h(w) - self._offset) - np.sum(w * self._tilt, axis=-1)

    def grad(self, w):
        return self._dh(np.asarray(w, dtype=float)) - self._tilt


class _Quadratic(_Shape):
    """The total restricted Hessian is diagonal with entries in [1, 4]."""
    def __init__(self, name, beta, spectrum, radius, direction):
        self.name = name
        self.beta = float(beta)
        self._delta = np.asarray(spectrum, dtype=float) - self.beta
        super().__init__(radius, direction)

    def _h(self, w):
        return 0.5 * np.sum(self._delta * w**2, axis=-1)

    def _dh(self, w):
        return self._delta * w


class _Ramp(_Shape):
    """Total curvature 1 + 3 clip((t - 0.2)/0.5, 0, 1), continuous everywhere."""
    name = "ramp"
    beta = 1.0

    def __init__(self, radius):
        super().__init__(radius, [1.0])

    @staticmethod
    def _parts(w):
        u = w[..., 0] - 0.2
        return np.clip(u, 0.0, 0.5), np.maximum(u - 0.5, 0.0)

    def _h(self, w):
        v, tail = self._parts(w)
        return v**3 + 0.75 * tail + 1.5 * tail**2

    def _dh(self, w):
        v, tail = self._parts(w)
        return (3.0 * (v**2 + tail))[..., None]


class _Crossed(_Shape):
    """Six smooth ridges with nonorthogonal normals in three dimensions.

    A has rows (e_i +/- e_j)/2 for i < j, hence A.T @ A = I.  The total
    Hessian 4I - 3 A.T diag(sech(u)^2) A lies between I and 4I.  The
    unequal widths and shifts give mixed partials in changing directions.
    """
    name = "crossed"
    beta = 4.0
    _A = 0.5 * np.array([[1, 1, 0], [1, -1, 0], [1, 0, 1],
                         [1, 0, -1], [0, 1, 1], [0, 1, -1]])
    _width = np.array([0.11, 0.29, 0.19, 0.36, 0.15, 0.23])
    _center = np.array([0.14, -0.08, 0.23, 0.07, -0.06, 0.18])

    def __init__(self, radius):
        super().__init__(radius, [4.0, 3.0, -2.0])

    def _u(self, w):
        return (w @ self._A.T - self._center) / self._width

    def _h(self, w):
        u = self._u(w)
        return -3.0 * np.sum(self._width**2 * np.logaddexp(u, -u), axis=-1)

    def _dh(self, w):
        return -3.0 * (self._width * np.tanh(self._u(w))) @ self._A


class _Shells(_Shape):
    """Off-center radial oscillation with t = ||w - center|| / scale.

    The radial and tangential eigenvalues of the added Hessian are
    -1.5 cos(t) and -1.5 sin(t)/t, both in [-1.5, 1.5]. At t = 0 both
    equal -1.5 by continuity. The total restricted spectrum is in [1, 4].
    """
    name = "shells"
    beta = 2.5
    _center = np.array([0.24, -0.08, 0.12, 0.07])
    _scale = 0.095

    def __init__(self, radius):
        super().__init__(radius, [3.0, -2.0, -1.0, 4.0])

    def _h(self, w):
        t = np.linalg.norm(w - self._center, axis=-1) / self._scale
        return 1.5 * self._scale**2 * np.cos(t)

    def _dh(self, w):
        z = w - self._center
        t = np.linalg.norm(z, axis=-1, keepdims=True) / self._scale
        return -1.5 * np.sinc(t / np.pi) * z


def families(radius=1.):
    """Return two anisotropic quadratics and three nonlinear objectives."""
    spectrum = np.array([1.0, 1.375, 2.125, 3.25, 4.0])
    return [
        # Equal clean gap contributions from the two extremal eigenvectors.
        _Quadratic("split", 4.0, [1.0, 4.0], radius, [2.0, -1.0]),
        # Equal gradient magnitudes at zero along the five active axes.
        _Quadratic("ladder", 1.0, spectrum, radius,
                   np.array([1.0, -1.0, -1.0, 1.0, 1.0]) / spectrum),
        _Ramp(radius),
        _Crossed(radius),
        _Shells(radius),
    ]


def _check():
    rng = np.random.default_rng(36715)
    for radius in (1.0, 0.02):
        shapes = families(radius)
        assert len(shapes) == len({s.name for s in shapes}) == 5
        for s in shapes:
            q = s.q
            zero = np.zeros((2, 3, q))
            assert s.phi(zero).shape == (2, 3) and np.all(s.phi(zero) == 0)
            assert s.grad(zero).shape == zero.shape and s.phi(np.zeros(q)) == 0
            np.testing.assert_allclose(np.linalg.norm(s.star), radius, atol=1e-15)
            S = np.linalg.qr(rng.normal(size=(13, q)))[0]
            x = S @ s.star
            np.testing.assert_allclose(s.beta*x + S @ s.grad(x @ S), 0, atol=2e-14)
            assert 0.5*radius**2 - 1e-14 <= -0.5*s.beta*(x@x) - s.phi(x@S) <= 2*radius**2 + 1e-14

            w = np.vstack((rng.normal(size=(384, q)), s.star, np.zeros(q)))
            if isinstance(s, _Ramp):
                w = np.vstack((w, [[0.2], [0.45], [0.7]]))
            if isinstance(s, _Shells):
                w = np.vstack((w, s._center))
            step = 2e-6
            wp = w[:, None, :] + step*np.eye(q)
            wm = w[:, None, :] - step*np.eye(q)
            numerical = (s.phi(wp) - s.phi(wm)) / (2*step)
            np.testing.assert_allclose(s.grad(w), numerical, atol=2e-8, rtol=2e-8)
            H = s.beta*np.eye(q) + (s.grad(wp) - s.grad(wm)) / (2*step)
            np.testing.assert_allclose(H, H.swapaxes(-2, -1), atol=2e-8)
            eig = np.linalg.eigvalsh(H)
            assert 1 <= s.beta <= 4 and eig.min() >= 1-2e-8 and eig.max() <= 4+2e-8
            if isinstance(s, _Quadratic):
                np.testing.assert_allclose(eig[0, [0, -1]], [1, 4], atol=2e-8)
            else:
                assert np.max(np.ptp(H, axis=0)) > 0.1
            if isinstance(s, _Crossed):
                # The Hessians cannot all be diagonalized by one rotation.
                assert np.linalg.norm(H[0] @ H[1] - H[1] @ H[0]) > 1e-5
            print(f"{s.name:8s} r={radius:g} q={q} sampled spectrum [{eig.min():.6f}, {eig.max():.6f}]")


if __name__ == "__main__":
    _check()
