"""Fixed held-out profiles.  Arguments are R = x.x and w = S.T @ x."""
import numpy as np


class _Diagonal:
    def __init__(self, name, u, background, spectrum):
        self.name = name
        self.u = np.asarray(u, dtype=float)
        self.a = float(background)
        self.spectrum = np.asarray(spectrum, dtype=float)

    def value(self, R, w):
        w = np.asarray(w)
        perp = np.asarray(R) - np.sum(w * w, axis=-1)
        return 0.5 * (self.a * perp + np.sum(self.spectrum * (w - self.u)**2, axis=-1))

    def pull(self, R, w):
        w = np.asarray(w)
        result = self.a * w - self.spectrum * (w - self.u)
        return np.broadcast_to(result, np.broadcast_shapes(np.shape(R) + (1,), result.shape))


class _Ellipsoid:
    name = "Ellipsoid"
    u = np.array([0.8, -0.6])
    alpha = 0.18
    spectrum = np.array([1., 0.3])
    sigma = 0.35

    def _terms(self, R, w):
        perp = np.asarray(R) - np.sum(w * w, axis=-1)
        z2 = (w - self.u)**2
        D = self.alpha * perp + np.sum(self.spectrum * z2, axis=-1)
        return perp + np.sum(z2, axis=-1), D, np.sqrt(1. + D / self.sigma**2)

    def value(self, R, w):
        E, D, t = self._terms(R, np.asarray(w))
        return 0.5 * E + 3. * D / (t + 1.)

    def pull(self, R, w):
        w = np.asarray(w)
        _, _, t = self._terms(R, w)
        return self.u + (3. / t[..., None]) * (self.alpha * w - self.spectrum * (w - self.u))


class _Slant:
    a = 3.75
    # Three orthonormal rows. Four nonorthogonal ridge directions are the columns.
    H = 0.5 * np.array([[1., 1., -1., -1.],
                        [1., -1., 1., -1.],
                        [1., -1., -1., 1.]])
    widths = np.array([0.09, 0.2, 0.4, 0.15])
    offsets = np.array([0.8, -1.2, 0.3, 1.4])

    def __init__(self, name, radius):
        self.name = name
        self.u = radius * (np.array([-2., 6., 3.]) / 7.)

    def value(self, R, w):
        w = np.asarray(w)
        perp = np.asarray(R) - np.sum(w * w, axis=-1)
        z = w - self.u
        v = (z @ self.H) / self.widths
        h = self.offsets + v
        diff = (np.logaddexp(h, -h) - np.logaddexp(self.offsets, -self.offsets)
                - v * np.tanh(self.offsets))
        return (0.5 * (self.a * perp + np.sum(z * z, axis=-1))
                + 3. * np.sum(self.widths**2 * diff, axis=-1))

    def pull(self, R, w):
        w = np.asarray(w)
        z = w - self.u
        h = self.offsets + (z @ self.H) / self.widths
        coeff = self.widths * (np.tanh(h) - np.tanh(self.offsets))
        result = self.a * w - z - 3. * (coeff @ self.H.T)
        return np.broadcast_to(result, np.broadcast_shapes(np.shape(R) + (1,), result.shape))


def suite():
    """Return the four boundary profiles in order, then the near-origin stress test."""
    return [
        _Diagonal("Spire", np.array([2., -3., 6.]) / 7., 1., [1., 2.25, 4.]),
        _Diagonal("Shelf", np.array([12., -4., 8., -1.]) / 15., 4., [1., 1.125, 2.8, 3.7]),
        _Ellipsoid(),
        _Slant("Slant", 1.),
        _Slant("SlantNear", 0.02),
    ]
