"""Rational certificate for the .16 simplex and ray on every inner cone."""
from fractions import Fraction as F
from math import comb, isqrt, prod


class I:
    """Closed rational interval arithmetic."""
    def __init__(self, x, y=None):
        self.l = F(x)
        self.u = self.l if y is None else F(y)
        assert self.l <= self.u

    def __add__(self, x):
        x = interval(x)
        return I(self.l+x.l, self.u+x.u)

    __radd__ = __add__

    def __neg__(self):
        return I(-self.u, -self.l)

    def __sub__(self, x):
        return self+(-interval(x))

    def __rsub__(self, x):
        return interval(x)+(-self)

    def __mul__(self, x):
        x = interval(x)
        vals = [a*b for a in (self.l,self.u) for b in (x.l,x.u)]
        return I(min(vals), max(vals))

    __rmul__ = __mul__

    def __pow__(self, n):
        assert n >= 0
        return prod([self]*n, start=I(1))


def interval(x):
    return x if isinstance(x, I) else I(x)


def root(x):
    d = 10**20
    n = isqrt((x*d*d).__floor__())
    return I(F(n,d), F(n+1,d))


D = F(".02592")
T = F("1.0001")
R = F(".16")
b = F(1,4)
a = root(1-b*b)
sig2 = F(".02")**2/128
gamma = root(2*D)* (1/T)
s_min, s_max = gamma.l, root(2*D).u
lam, mu, m = F(".044"), F(".01144"), F(".395")
tau = F(7,8)


def M(k):
    return prod(F(111+2*i,111+2*i+k) for i in range(8))


def L(k):
    return prod(F(1+2*i,61+2*i) for i in range(k))


def pilot(s):
    A, B, H = R*a, R*b, -b*s
    eta = lam - R*s
    assert (R*a.l > 0 and R < a.l*s.l)
    # Removing the positive part can underestimate the squared residual.
    # Upper-bound the entire squared residual on the exceptional event.
    r = F(".65")
    assert (b*s.u/R+b*r)**2 < (1-b*b)*(1-r*r)/2
    bad = (1-r*r)**30 + 1-survival(F(1,2),55,8)
    assert eta.l > 0 and mu+eta.u < F(".02")
    correction = F(".02")**2*bad
    assert correction < F("3e-11")
    j, n = F(3,2)*A*A, 3*A*H
    c, e = F(3,2)*H*H-mu, F(3,2)*B*B
    f, g = 3*A*B, eta+3*B*H
    assert j.l > 0 and n.u < 0 and (c+e).u < 0 and f.l > 0 and g.l > 0
    P0 = j*j*M(4) + M(2)*(n*n+2*j*c) + c*c + 2*j*n*M(3) + 2*M(1)*n*c
    P1 = (-2*j*j*M(4) + M(2)*(2*j*e+f*f-n*n-2*j*c) + 2*c*e + g*g
          - 3*j*n*M(3) + 2*M(1)*(n*e+f*g-F(1,2)*n*c))
    P2 = (j*j*M(4) - M(2)*(2*j*e+f*f) + e*e + F(3,4)*j*n*M(3)
          + 2*M(1)*(-F(1,2)*(n*e+f*g)-F(1,8)*n*c))
    P3 = -F(1,4)*M(1)*(n*e+f*g)
    assert P2.u*L(2) + max(0,P3.u)*L(3) < 0
    slope = 1 - 61*(1+tau)*P1.u*L(1)/lam**2
    intercept = m*m+61*((1+tau)*(P0.u+correction)+(1+1/tau)*sig2)/lam**2
    return slope, intercept


def terminal():
    A, B = F(".2"), F(".3125")
    assert A*gamma.u < b*s_min and B*gamma.u < a.l*s_min
    assert B*gamma.l > b*s_max
    threshold = (F(3,2)*(A*gamma.u)**2 + 4*root(sig2).u
                 + F(3,2)*(B*gamma.u-b*s_min)**2)/(s_min*gamma.l*(A+B))
    assert threshold < m
    print("upper threshold", float(threshold))
    # Gain for cap-normalized length a0 is a0*z-a0²/2. Compare with
    # c*(z²-m²) at both ends, then use concavity in z.
    a0 = F(".1")/T
    for c, upper in ((F(".11"),1),(F(".14"),F(".837"))):
        for z in (m,upper):
            assert a0*z-a0*a0/2 >= c*(z*z-m*m)
    assert F(".837")**2 > F(".70")
    assert F(".11")*(F(".70")-p0) >= F(".14")*(p1-p0)


def scored_cone():
    K = F(".115")
    cap = 1/F("1.15")
    A, B = F(".2"), F(".3125")
    h = root(1+K*K).u
    assert R < s_min and F(".1")*h < K and B*h > K
    threshold = (F(3,2)*A*A + 4*root(sig2).u/s_min**2
                 + F(3,2)*(B*h-K)**2)/(A+B)
    assert threshold < F(".50")
    # Saturated gain with m=.50.
    a0 = F(".1")/T
    for z in (F(".50"),1):
        assert a0*z-a0*a0/2 >= F(".11")*(z*z-F(1,4))
    lam_min = s_min*R*(1-cap*K)
    W = cap*s_max*R + F(3,2)*K*K*R*R
    def moment_lower(p):
        return p - F(1,4) - 61*(sig2 + 2*root(sig2).u*W*p/61
                               + 3*W*W*p*p/(61*63))/lam_min**2
    # Concavity in p permits checking the endpoints.
    p = F(".54")
    low = min(moment_lower(p),moment_lower(1))
    mass = survival(p,30,34)
    gain = F(".11")*low*mass*2/T**2
    print("scored upper threshold, squared cosine excess", float(threshold), float(low))
    print("scored lower mass, gain fraction",float(mass),float(gain))
    assert gain > F(".00117")


def survival(t, left, right):
    n = left+right-1
    return sum(comb(n,i)*t**i*(1-t)**(n-i) for i in range(left))


def tail_mean(t):
    return F(30,64)*survival(t,31,34)-t*survival(t,30,34)


p0, p1, alpha = F(".606"), F(".66"), F(".688")
if __name__ == "__main__":
    N = 64
    knots = [s_min + (s_max-s_min)*i/N for i in range(N+1)]
    lines = [pilot(I(x,y)) for x,y in zip(knots, knots[1:])]
    slope, intercept = min(a for a,b in lines), max(b for a,b in lines)
    print("lower slope, upper intercept",float(slope),float(intercept))
    assert slope > alpha and intercept < alpha*p0
    terminal()
    tail = tail_mean(p0)-tail_mean(p1)
    gain = F(".14")*alpha*tail*2/T**2
    print("truncated beta mean",float(tail))
    print("expected improvement fraction lower bound", float(gain))
    assert gain > F(".000051")
    scored_cone()
    print("PASS")

