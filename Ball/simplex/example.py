"""Rational certificate for the acute-faced tetrahedron in extremizer.md.

Uses only the standard library. Errors are normalized to Lipschitz constant 1.
Run with python3 example.py.
"""

from fractions import Fraction as F
from itertools import combinations


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def scale(c, v):
    return tuple(c * a for a in v)


def add(*vectors):
    return tuple(map(sum, zip(*vectors)))


def diff(u, v):
    return add(u, scale(-1, v))


def sq(v):
    return dot(v, v)


def verify():
    if not __debug__:
        raise RuntimeError("Run without -O to enable certificate checks.")
    samples = (1, 2, 3, 4)
    rows, cols = (1, 3, 4), (0, 2)
    x = {
        1: (F(1, 2), 1, 1),
        2: (F(1, 2), -1, -1),
        3: (F(-1, 2), 1, -1),
        4: (F(-1, 2), -1, 1),
    }
    d = {i: F(a, 88) for i, a in enumerate((-88, 31, -5, 31, 31))}
    assert sum(d.values()) == 0
    x[0] = add(*(scale(d[i], x[i]) for i in samples))
    assert x[0] == (F(-9, 44), F(9, 22), F(9, 22))
    for face in combinations(samples, 3):
        sides = [sq(diff(x[i], x[j])) for i, j in combinations(face, 2)]
        assert sorted(sides) == [5, 5, 8]
        assert 2 * max(sides) < sum(sides)

    def error(f):
        return sum(d[i] * f(x[i]) for i in d)

    def gram(v):
        return add(*(scale(d[i] * dot(v, x[i]), x[i]) for i in d))

    v = (3, -2, -2)
    eigenpairs = [(v, F(-31, 176)), ((0, 1, -1), F(31, 22)),
                  ((4, 3, 3), F(155, 242))]
    for a, lam in eigenpairs:
        assert gram(a) == scale(lam, a)
    for (a, _), (b, _) in combinations(eigenpairs, 2):
        assert dot(a, b) == 0
    half_trace = error(lambda u: sq(u) / 2)
    assert half_trace == sum(lam for _, lam in eigenpairs) / 2 == F(3627, 3872)
    best_quadratic = sum(abs(lam) for _, lam in eigenpairs) / 2

    def projected(u):
        return dot(v, diff(u, x[0]))

    mu12 = d[1] * projected(x[1]) / projected(x[2])
    assert (projected(x[1]), projected(x[2]), mu12) == (F(-1, 4), F(31, 4), F(-1, 88))

    def quadratic(u):
        return sq(diff(u, x[0])) / 2 - projected(u) ** 2 / sq(v)

    assert error(quadratic) == best_quadratic == F(4309, 3872)
    simple = error(lambda u: quadratic(u) + max(F(0), -projected(u)) ** 2 / sq(v))
    assert simple - best_quadratic == F(31, 88 * 16 * 17)

    # The columns correspond to x_0 and x_2, including x_0 with mass one.
    pi = {(i, j): F(a, 176)
          for i, masses in zip(rows, ((62, 0), (57, 5), (57, 5)))
          for j, a in zip(cols, masses)}
    assert all(mass >= 0 for mass in pi.values())
    t = (1, -1, -1)
    w = {0: (0, 0, 0), 2: scale(F(62, 57), t)}
    u = {i: diff(x[i], scale(pi[i, 2] / d[i], w[2])) for i in rows}
    z = {(i, j): add(u[i], w[j]) for i, j in pi}
    for i in rows:
        assert sum(pi[i, j] for j in cols) == d[i]
        assert add(*(scale(pi[i, j], z[i, j]) for j in cols)) == scale(d[i], x[i])
    for j in cols:
        assert sum(pi[i, j] for i in rows) == -d[j]
        assert add(*(scale(pi[i, j], z[i, j]) for i in rows)) == scale(-d[j], x[j])

    lo, hi = F(-29, 38), F(5, 2)
    h = scale(lo / sq(t), t)

    def projection(point):
        s = max(lo, min(hi, dot(t, point)))
        return scale(s / sq(t), t)

    for (i, j), mass in pi.items():
        if mass:
            assert projection(z[i, j]) == projection(x[j]) == add(h, w[j])
            assert diff(x[i], projection(x[i])) == diff(u[i], h)
            assert diff(z[i, j], projection(z[i, j])) == diff(u[i], h)

    row_variance = sum(a * sq(diff(z[i, j], x[i])) for (i, j), a in pi.items())
    col_variance = sum(a * sq(diff(z[i, j], x[j])) for (i, j), a in pi.items())
    bound = (row_variance + col_variance) / 2
    assert row_variance == F(155, 836)
    assert bound == half_trace + row_variance
    exact = error(lambda point: sq(diff(point, projection(point))) - sq(point) / 2)
    assert max(dot(t, point) for point in x.values()) == hi
    hinge = error(lambda point: sq(point) / 2 - max(F(0), dot(t, point) - lo) ** 2 / sq(t))
    assert exact == hinge == bound == F(82553, 73568)
    assert exact - best_quadratic == F(31, 3344)
    assert best_quadratic < simple < exact
    print(f"mu_12 = {mu12}")
    print(f"best quadratic = {best_quadratic}")
    print(f"simple witness gain = {simple - best_quadratic}")
    print(f"segment extremizer = transport bound = {exact}")
    print(f"sharp gain over quadratics = {exact - best_quadratic}")


if __name__ == "__main__":
    verify()
