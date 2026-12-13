"""Four fixed low-rank test functions. Only orientation and requested gap vary.

For an orthonormal frame S and w = S.T @ x, the caller evaluates
    f(x) = beta * ||x||^2 / 2 + phi(w).
The method grad returns only the gradient of phi. Rows are samples.

Write F(u) = beta * ||u||^2 / 2 + P(u) and v for a fixed unit vector.
Subtract the tangent slope g = grad F(v) and set
    D = g.v - F(v) + F(0),   r = sqrt(gap / D),
    phi(w) = r^2 [P(w/r) - P(0)] - r g.w.
The restricted gradient is r [grad F(w/r) - g]. Thus the unique
minimizer is S @ (r*v) with value -r^2 D = -gap. Curvature is that of
F at w/r on the frame and beta on its orthogonal complement. Since
F is 1-strongly convex, D >= 1/2 and r <= sqrt(2*gap) < 1 here.

Run this file directly to check the identities and finite differences.
"""
import numpy as np


class _Family:
    def __init__(self, name, beta, direction, gap, profile, derivative):
        self.name = name
        self.beta = float(beta)
        v = np.asarray(direction, dtype=float)
        self.q = v.size
        v = v / np.linalg.norm(v)
        self._profile = profile
        self._derivative = derivative
        self._offset = profile(np.zeros_like(v))
        self._slope = self.beta * v + derivative(v)
        drop = self._slope @ v - 0.5 * self.beta * (v @ v) - (profile(v) - self._offset)
        self._r = float(np.sqrt(gap / drop))
        self.star = self._r * v

    def phi(self, w):
        u = np.asarray(w) / self._r
        return self._r**2 * (self._profile(u) - self._offset - u @ self._slope)

    def grad(self, w):
        u = np.asarray(w) / self._r
        return self._r * (self._derivative(u) - self._slope)


def _quadratic(name, beta, eigenvalues, direction, gap):
    # The Hessian on S is exactly diag(eigenvalues).
    delta = np.asarray(eigenvalues) - beta
    return _Family(name, beta, direction, gap,
                   lambda u: 0.5 * ((u * u) @ delta), lambda u: u * delta)


def _frame(normal):
    # Stack two orthogonal bases. T.T @ T = I, so compression of a
    # diagonal Hessian by T stays between its smallest and largest entries.
    h = np.asarray(normal, dtype=float)
    eye = np.eye(h.size)
    reflection = eye - 2 * np.outer(h, h) / (h @ h)
    return np.vstack((eye, reflection)) / np.sqrt(2.0)


def _ripple(gap):
    # Hessian 2.5 I - 0.049 T.T diag(sin(z)) T lies in [2.451, 2.549].
    t = _frame([2, -1, 3, 2, 1])
    phase = np.array([0.3, -1.1, 0.8, 2.0, -2.3, 1.5, 0.1, -0.8, 2.4, -0.5])
    width = 0.14

    def profile(u):
        z = (u @ t.T) / width + phase
        return 0.049 * width**2 * np.sin(z).sum(axis=-1)

    def derivative(u):
        z = (u @ t.T) / width + phase
        return 0.049 * width * (np.cos(z) @ t)

    return _Family("ripple", 2.5, [4, -2, 1, 3, -3], gap, profile, derivative)


def _ridges(gap):
    # Hessian 1.01 I + 2.98 T.T diag(sech(z)^2) T lies in [1.01, 3.99].
    # The two bases produce noncommuting Hessians as the active ridges change.
    t = _frame([2, 3, 1, -2, -1, 2])
    phase = np.array([0, 3, -2.2, 0.5, 0, 2.5, 0.1, -2, 0.4, 2.8, -3, 0])
    width = 0.18

    def profile(u):
        z = (u @ t.T) / width + phase
        # log(2 cosh(z)) avoids overflow and its constant cancels in phi.
        return 2.98 * width**2 * np.logaddexp(z, -z).sum(axis=-1)

    def derivative(u):
        z = (u @ t.T) / width + phase
        return 2.98 * width * (np.tanh(z) @ t)

    return _Family("ridges", 1.01, [5, -4, 3, -1, 2, -2], gap, profile, derivative)


def families(gap):
    """Return two narrow-band and two full-range instances for 0 < gap <= 1/2."""
    if not 0 < gap <= 0.5:
        raise ValueError("gap must be in (0, 0.5]")
    return [
        _quadratic("split", 2.512, [2.451, 2.516, 2.549], [2, -1, 2], gap),
        _ripple(gap),
        _quadratic("valley", 3.92, [1.0, 2.35], [1, -0.21], gap),
        _ridges(gap),
    ]


def _check():
    rng = np.random.default_rng(7361)
    for gap in (0.00648, 0.00162, 0.02592):
        for index, obj in enumerate(families(gap)):
            lo, hi = (2.45, 2.55) if index < 2 else (1.0, 4.0)
            q = obj.q
            s = np.linalg.qr(rng.normal(size=(13, q)))[0]
            xstar = s @ obj.star

            def value(x):
                return obj.beta * np.sum(x * x, axis=-1) / 2 + obj.phi(x @ s)

            def gradient(x):
                return obj.beta * x + obj.grad(x @ s) @ s.T

            assert 1 <= q <= 6 and lo <= obj.beta <= hi and np.linalg.norm(xstar) <= 1
            assert value(np.zeros(13)) == 0
            assert np.all(value(np.zeros((2, 3, 13))) == 0)
            np.testing.assert_allclose(value(xstar), -gap, atol=1e-15, rtol=0)
            np.testing.assert_allclose(gradient(xstar), 0, atol=1e-14)
            points = rng.normal(size=(3, 4, 13)) * obj._r
            points[0, 0] = xstar
            points[0, 1] = 0
            step = obj._r * 1e-5
            plus = points[..., None, :] + step * np.eye(13)
            minus = points[..., None, :] - step * np.eye(13)
            fd = (value(plus) - value(minus)) / (2 * step)
            np.testing.assert_allclose(gradient(points), fd, atol=2e-9, rtol=0)
            hess = (gradient(plus) - gradient(minus)) / (2 * step)
            np.testing.assert_allclose(hess, hess.swapaxes(-1, -2), atol=1e-8, rtol=0)
            eig = np.linalg.eigvalsh(hess)
            assert eig.min() >= lo - 1e-8 and eig.max() <= hi + 1e-8
            if obj.name in ("ripple", "ridges"):
                a, b = hess[0, :2]
                assert np.linalg.norm(a @ b - b @ a) > 1e-8
    print("All 12 family/gap checks passed.")


if __name__ == "__main__":
    _check()
