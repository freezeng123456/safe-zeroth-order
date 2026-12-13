"""One-sided integer quadrature for the Haar row and projection event."""
from math import factorial, isqrt

N = 1000
S = 10**30
# Upper |z| and upper |t| in units of 1/N, followed by the uncovered strip.
STRIPS = [(120, 376), (190, 366), (250, 350), (340, 325), (420, 300), (N, 0)]


def ceil_div(a, b):
    return -(-a // b)


def beta_upper(k):
    """Upper bound times S on P(Beta(31/2,48) >= x), using |a| <= k/N."""
    if k >= 600:
        return S
    p, q = 600**2 - k*k, N*N - k*k  # x = p/q
    root = isqrt(p*S*S // q)
    # CDF = x^(31/2) sum_{j=0}^47 (31/2)_j (1-x)^j / j!.
    # Replace sqrt(x) by root/S. Keep the other factors exact.
    f = (2*q)**47 * factorial(47)
    term = p**15 * root * f
    acc = term
    for j in range(47):
        term, rem = divmod(term * (31 + 2*j) * (q-p), 2*q * (j+1))
        assert rem == 0
        acc += term
    assert 0 <= acc <= S * q**15 * f
    return S - acc // (q**15 * f)


def display(p, q):
    """Round up to twelve decimal places."""
    return '0.%012d' % ceil_div(p*10**12, q)


def check():
    assert N == 1000 and S % N == 0
    root = [isqrt((N*N-i*i)*S*S // (N*N)) for i in range(N+1)]
    # Left endpoint density factors, each rounded up in units of 1/S.
    weight = [ceil_div(S * (N*N-i*i)**62, N**124) for i in range(N)]
    tails = [beta_upper(k) for k in range(601)]
    assert all(x <= y for x, y in zip(tails, tails[1:]))
    # Pairs (z,t) and (-z,-t) contribute equally. 63/pi < 21.
    multiplier = 31 * 2 * 21
    denominator = S**3 * N**2
    total = start = 0
    for end, low in STRIPS:
        block = 0
        for i in range(start, end):
            lo, hi = root[i+1], root[i]+1
            wt_z = ceil_div(weight[i] * hi, S)
            row = 0
            for j in range(low, N):
                # Bound N*|a| for opposite and equal signs of z and t.
                plus = 4*(i+1)*S + 3*(j+1)*hi
                minus = max(4*(i+1)*S - 3*j*lo, 3*(j+1)*hi - 4*i*S)
                kp = min(600, ceil_div(plus, 5*S))
                km = min(600, ceil_div(minus, 5*S))
                assert 0 <= km <= kp
                row += weight[j] * (tails[kp] + tails[km])
            block += wt_z * row
        total += multiplier * block
        print('N|z| in [%d,%d], N|t| >= %d, charge <=' % (start, end, low),
              display(multiplier * block, denominator))
        start = end
    print('N =', N, 'scale =', S, '31-fold charge <=', display(total, denominator))
    assert start == N and total*10000 < denominator
    return total, denominator


if __name__ == '__main__':
    check()
