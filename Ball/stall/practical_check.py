"""Exact one-sided bounds for practical.md. Only printed percentages use floats."""
from fractions import Fraction as Q
from math import comb, isqrt, prod


def sqrt_bounds(x):
    """Nonnegative lower and upper rational bounds on sqrt(x)."""
    scale = 10**18
    n = isqrt(x.numerator * scale**2 // x.denominator)
    lo, hi = Q(n, scale), Q(n + 1, scale)
    assert 0 <= lo and lo**2 <= x < hi**2
    return lo, hi


def limits(d, c=Q(".02")):
    delta_lo, delta_hi = sqrt_bounds(c**2 / d)
    e = Q(".99999") * delta_lo
    assert 0 < e and e**2 < c**2 / d and 8 * delta_hi < 3
    return delta_lo, delta_hi, e


def fixed(d, D, c=Q(".02")):
    k = d // 2
    assert d % 2 == 0 and 0 < 2 * D <= 1
    e = limits(d, c)[2]
    M = Q("1.5")
    a = Q("1.866")
    assert 1 + (2 * a - 1)**2 / (4 * a) < 2
    density = sqrt_bounds(Q(d - 1) / Q("6.28"))[1]

    def cap(L2):
        t = L2 / (2 * D + L2)
        # (1-t)^((d-1)/2) / sqrt(t), t the squared cosine.
        return (density * (1 - t)**(d // 2 - 1) *
                sqrt_bounds((1 - t) / t)[1] / (d - 1))

    sites = k * cap(2 * M * e)
    sums = k * k * (k + 1) // 2 * cap(2 * a * M * e)
    return sites + sums


def adaptive(d, D, L, R, c=Q(".02"), r=20):
    """Lower bound on (D - worst expected final gap) / D."""
    k = d // 2
    n = (k - 2) // 2
    assert 0 < n and 2 * n + 2 <= k and 0 < R <= 1 and L >= 0
    lo, hi, _ = limits(d, c)
    assert 8 * hi / 3 <= R**2
    B0 = sqrt_bounds(6 * hi)[1]
    B = B0 + L * (8 * hi / 3) / 6
    variance = n * (hi / R + L * R**2 / (2 * sqrt_bounds(Q(d - 1))[0]))**2
    # A smaller tail threshold is conservative.
    t = Q(9, 4) * 6 * lo / (2 * D)
    moment = prod(Q(n + 2 * i, d + 2 * i) for i in range(r))
    tail = moment * Q((r - 1)**(r - 1), r**r) / t**(r - 1)
    return (2 * D * (Q(n, d) - tail) - variance - B**2) / (5 * D)


def success(d, D, fraction, c=Q(".02")):
    """At Delta=D, R=1 and L=0, probability of savings > fraction times D."""
    n = (d // 2 - 2) // 2
    lo, hi, _ = limits(d, c)
    assert d % 2 == 0 and n % 2 == 1 and n > 1
    assert 0 <= fraction * D < 6 * lo / 4
    t = (6 * hi + 5 * fraction * D + n * hi**2) / (2 * D)
    assert 0 < t < 1
    # Drop the last pilot axis for the probability bound, retaining all n errors.
    a, b = (n - 1) // 2, (d - n + 1) // 2
    N = a + b - 1
    return sum(comb(N, j) * t**j * (1 - t)**(N - j) for j in range(a))


if __name__ == "__main__":
    # Percentages in practical.md, rounded strictly outward.
    claims = {
        192: (".452", ("1.82", "1.14", ".69", None, None)),
        240: (".434", ("3.29", "2.66", "2.25", "1.75", ".78")),
        256: (".298", ("3.50", "2.87", "2.46", "1.96", ".99")),
    }
    for d in (192, 240, 256):
        D = Q(".022" if d == 192 else ".024")
        upper = fixed(d, D)
        ceiling, floors = claims[d]
        assert 100 * upper < Q(ceiling)
        print("d", d, "k", d // 2, "D", float(D), "fixed % <", float(100 * upper))
        pairs = (("0", "1"), ("0", ".34"), (".25", ".34"),
                 (".5", ".34"), ("1", ".27"))
        for (L, R), floor in zip(pairs, floors):
            if floor is None:
                continue
            lower = adaptive(d, D, Q(L), Q(R))
            assert 100 * lower > Q(floor) > Q(ceiling)
            print("  L", L, "R", R, "adaptive % >", float(100 * lower),
                  "difference in points >", float(100 * (lower - upper)))
        tail_claims = {
            192: ("82.30", "62.53", "20.98"),
            240: ("98.43", "91.97", "51.84"),
            256: ("99.19", "94.74", "57.95"),
        }
        for pct, floor in zip((0, 1, 3), tail_claims[d]):
            probability = success(d, D, Q(pct, 100))
            assert 100 * probability > Q(floor)
            print("  probability (%) of saving more than", pct, "% of D >",
                  float(100 * probability))
