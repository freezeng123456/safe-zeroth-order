"""Four deterministic hidden-subspace objectives for an independent test.

The caller chooses an orthonormal embedding S. For w = S.T @ x and
z = x - S @ w the full objective is

    beta * ||z||^2 / 2 + G(w) - G(0) - grad G(star) @ w.

Thus the minimum is at S @ star. Only the linear tilt changes with radius.
The exposed phi and grad omit the full-dimensional beta quadratic.
"""

import numpy as np


class _Family:
    def __init__(self, name, beta, direction, radius, value, gradient):
        self.name = name
        self.beta = float(beta)
        self.q = len(direction)
        v = np.asarray(direction, dtype=float)
        self.star = radius * (v / np.linalg.norm(v))
        self._value = value
        self._gradient = gradient
        self._offset = value(np.zeros(self.q))
        self._tilt = gradient(self.star)

    def phi(self, w):
        w = np.asarray(w, dtype=float)
        return (self._value(w) - self._offset
                - np.sum(w * (self._tilt + 0.5 * self.beta * w), axis=-1))

    def grad(self, w):
        w = np.asarray(w, dtype=float)
        return self._gradient(w) - self._tilt - self.beta * w


def _quadratic(name, beta, spectrum, direction, radius):
    h = np.asarray(spectrum, dtype=float)
    return _Family(name, beta, direction, radius,
                   lambda w: 0.5 * np.sum(h * w**2, axis=-1),
                   lambda w: h * w)


def _hinges(radius):
    # Each pair of rows is an orthonormal basis. The sum of the active
    # row outer products is between 0 and 2I, including one-sided limits.
    # Each squared positive part is C1 across its switching line.
    rows = np.array([[1., 0.], [0., -1.], [0.8, -0.6], [0.6, 0.8]])
    levels = np.array([0.06, 0.34, 0.20, -0.13])

    def active(w):
        return np.maximum(w @ rows.T - levels, 0.)

    def value(w):
        return (0.5 * np.sum(w**2, axis=-1)
                + 0.75 * np.sum(active(w)**2, axis=-1))

    def gradient(w):
        return w + 1.5 * (active(w) @ rows)

    return _Family("hinge_frames", 1.7, [4, -3], radius, value, gradient)


def _elliptic(radius):
    # With u = D^(1/2)(w - center), r = sqrt(delta^2 + u.T @ u),
    # the extra Hessian is 3 delta/r D^(1/2) (I - u u.T/r^2) D^(1/2).
    # This lies between 0 and 3I. The offset breaks radial symmetry
    # about the origin and the curvature decreases away from the center.
    diagonal = np.array([1., 0.85, 0.55, 0.35, 0.15])
    center = np.array([-0.10, -0.09, 0.10, -0.04, 0.09])
    delta = 0.24

    def scale(w):
        return np.sqrt(delta**2 + np.sum(diagonal * (w - center)**2, axis=-1))

    def value(w):
        return 0.5 * np.sum(w**2, axis=-1) + 3. * delta * scale(w)

    def gradient(w):
        return w + 3. * delta * diagonal * (w - center) / scale(w)[..., None]

    return _Family("elliptic_pseudohuber", 3.2, [7, -4, 2, 3, 1], radius,
                   value, gradient)


def families(radius=1.):
    """Return four fixed objectives whose minimizers have the given norm."""
    radius = float(radius)
    if not 0. <= radius <= 1.:
        raise ValueError("radius must be in [0, 1]")
    return [
        _quadratic("quad_soft_axis", 3.85, [1., 1.55, 2.65, 3.75],
                   [6, -2, 1, 1], radius),
        _quadratic("quad_stiff_axis", 1.15, [1.3, 2.4, 4.],
                   [-1, 3, 7], radius),
        _hinges(radius),
        _elliptic(radius),
    ]


def _check():
    rng = np.random.default_rng(714161)
    for radius in (1., 0.02, 0.):
        for obj in families(radius):
            q = obj.q
            assert 1 <= q <= 5 and 1. <= obj.beta <= 4.
            np.testing.assert_allclose(np.linalg.norm(obj.star), radius, atol=1e-15)
            assert obj.phi(np.zeros(q)) == 0.
            np.testing.assert_allclose(obj.grad(obj.star) + obj.beta * obj.star,
                                       np.zeros(q), atol=2e-15)
            w = rng.normal(size=(4, 96, q))
            w *= np.array([0.001, 0.1, 1., 3.])[:, None, None]
            assert obj.phi(w).shape == w.shape[:-1]
            assert obj.grad(w).shape == w.shape
            step = 1e-6
            fd = np.stack([(obj.phi(w + step * e) - obj.phi(w - step * e))
                           / (2. * step) for e in np.eye(q)], axis=-1)
            np.testing.assert_allclose(fd, obj.grad(w), rtol=2e-7, atol=5e-8)

            # Exercise the full objective and gradient after embedding.
            s, _ = np.linalg.qr(rng.normal(size=(64, q)))
            x = w @ s.T + rng.normal(size=(4, 96, 64)) * 0.05
            optimum = s @ obj.star
            gap = (obj.phi(x @ s) - obj.phi(optimum @ s)
                   + 0.5 * obj.beta * (np.sum(x**2, axis=-1) - optimum @ optimum))
            dist2 = np.sum((x - optimum)**2, axis=-1)
            assert np.all(gap >= 0.5 * dist2 - 1e-12)
            assert np.all(gap <= 2.0 * dist2 + 1e-12)

            v = rng.normal(size=w.shape)
            diff = obj.grad(w + v) - obj.grad(w) + obj.beta * v
            norm2 = np.sum(v**2, axis=-1)
            assert np.all(np.sum(diff * v, axis=-1) >= norm2 - 1e-12)
            assert np.all(np.sum(diff**2, axis=-1) <= 16. * norm2 + 1e-12)
    print("All four families passed at radii 1, 0.02 and 0.")


if __name__ == "__main__":
    _check()
