"""Outward certificate for truncated.md, using Python integer arithmetic only."""
from fractions import Fraction as Q
from math import isqrt

d, k, N, n = 1536, 768, 1534, 1535
a, B, eta, delta, c, alpha = map(Q, ('.187', '.193', '.0735', '.079', '.8195', '.91'))
ell, s = Q(3, 4), Q(1, 2)
# Use S units for the integer quadrature and for square-root enclosures.
S = 10**12


def down(x):
    return (x.numerator*S)//x.denominator


def up(x):
    return -down(-x)


def root(x):
    return Q(isqrt(x.numerator*S*S//x.denominator), S)


def highroot(x):
    return root(x)+Q(1, S)


def exp_lower(x):
    term = total = Q(1)
    for i in range(1, 101):
        term *= x/i
        total += term
    return total


A0, A1 = root(1-B*B), highroot(1-B*B)
G0, G1 = A0-a, A1-a
b2 = a*a+B*B
b0, b1 = root(b2), highroot(b2)
r0, r1 = eta*b0, eta*b1
D0, D1 = Q('.4')*r0, Q('.4')*r1
bp0, bp1 = root((a+D0)**2+B*B), highroot((a+D1)**2+B*B)
L0, L1 = (a+D0)/bp1, (a+D1)/bp0
M0, M1 = B/bp1, B/bp0
radius0 = root(r0*r0+D0*D0+2*D0*delta*r0)
radius1 = highroot(r1*r1+D1*D1+2*D1*delta*r1)
tau0 = radius0/highroot(bp1*bp1-radius0*radius0)
tau1 = radius1/root(bp0*bp0-radius1*radius1)
eps = Q('.000000023')  # |2R-1|>.22 or |Z|>.16
eps_p = Q('.000008')   # ||Pr||^2>.59


def base():
    assert a*A0+B*B-b2/ell > r1*(1+b1/ell)
    assert 2/exp_lower((k+1)*Q('.22')**2/2)+2/exp_lower(n*Q('.16')**2/2) < eps
    assert 2/exp_lower((k+1)*Q('.18')**2/2) < eps_p
    # Use 2.409 in the high-rank entropy bound, with .001 to spare.
    assert exp_lower(Q('2.408'))*(1-alpha) > 1
    assert exp_lower((1-alpha)*N/2) > 2001
    u0, u1 = root(s), highroot(s)
    F0, F1 = root(1-L1*L1*s), highroot(1-L0*L0*s)
    assert F0 > Q('.8') and tau1 < Q('.1')
    w = Q(1, 2*(d+2))
    Dlt0 = L0**2*w+M0**2*(s*s-w)/n
    Dlt1 = L1**2*w+M1**2*(s*s-w)/n
    D20 = L0**4*s*w+2*L0**2*M0**2*(s*s-w)/n
    D21 = L1**4*s*w+2*L1**2*M1**2*(s*s-w)/n+3*M1**4*s**3/(n*(n+2))
    W0, W1 = s*s*L0**2+Dlt0, s*s*L1**2+Dlt1
    # Symmetric Taylor bounds for U and R U.
    eu = u1-w/(8*s*u1)
    erv = L0*(s*u0+Q(3, 8)*w/u1)
    erf = (s*F0-Dlt1/(2*F0)-D21/(2*F0*(F0+Q('.76'))**2)
           -eps/(2*F0**3))
    erfv = highroot((s-W0)*W1)-D20+Dlt1**2/s
    j = erf+tau0*erv
    j2 = s-(1-tau1**2)*W0+2*tau1*erfv
    # Lower bound on E[U(U-lambda' V)/F].
    ell0 = (M0**2*(s/F1+Dlt0/(2*F1**3))
            -L1**2*M1**2*(s*s-w)/(n*F0**3)-5*eps)
    assert j > 0 and ell0 > 0 and bp0-D1*L1 > 0
    eq = (bp1-D0*L0)*tau1*eu-D0*ell0
    return 2*(1-b2/ell-4*G1**2*s+6*c*G0*j-2*c*eq
              -ell*c*c*((1+tau1*tau1)*s+3*j2))


# Integer ceiling division with y positive. A fixed-point number x denotes x/S.
def ceil(x, y):
    return (x+y-1)//y


def mul(x, y):
    return ceil(x*y, S)


def power(x, p):
    r = S
    while p:
        if p % 2:
            r = mul(r, x)
        x = mul(x, x)
        p //= 2
    return r


def log_inverse(x):
    """Upper bound on S log(S/x) using 2*atanh and powers of two."""
    assert 0 < x <= S
    acc = 0
    while 2*x < S:
        x *= 2
        acc += 693147180560  # checked by the same series below
    t = ceil((S-x)*S, S+x)
    v = t
    for i in range(1, 31, 2):
        acc += ceil(2*v, i)
        v = mul(mul(v, t), t)
    return acc+ceil(3*v, 31)


def log_two():
    # Independent check on the rounding used in log_inverse.
    return 2*sum(Q(1, i*3**i) for i in range(1, 31, 2))+Q(3, 31*3**31)


def mass(dim, left, right):
    """Upper bound on S times a sphere-coordinate interval probability."""
    assert -S < left < right < S
    cen = (left+right)//2
    assert 2*cen == left+right
    corner = max(abs(left), abs(right))
    h = right-left
    t = S-cen*cen//S
    fac = power(t, (dim-3)//2)
    if dim % 2 == 0:
        fac = mul(fac, isqrt(t*S)+1)
    # Symmetric midpoint integral with a bound on the second derivative.
    near = max(0, abs(cen)-h//2)
    top = power(S-near*near//S, (dim-7)//2)
    extra = ceil(h*h*(dim-3)*(dim-5)*corner*corner*top, 24*S**4)
    constant = isqrt((dim-1)*S*S*100000//628318)+1
    return ceil(h*constant*(fac+extra), S*S)


def entropy_table():
    """Integral tail bounds at a grid of nonnegative hit thresholds."""
    dt, extent = S//20000, S//5
    assert exp_lower(N*Q(1, 5)**2/2) > S
    assert log_two()*S < 693147180560
    tab = [0]*(extent//dt+1)
    tail = 1  # subgaussian remainder after .2
    for i in range(len(tab)-1, -1, -1):
        if i+1 < len(tab):
            tail += mass(N, i*dt, (i+1)*dt)
        p = min(tail, S//2)
        ent = mul(p, log_inverse(p))+mul(S-p, log_inverse(S-p))
        tab[i] = 2*ent+ceil(2409*p, 1000)
    assert all(v <= 4*S for v in tab)
    return tab, dt


def row_tables():
    """Integrate out the row coordinate X for lower and upper bins of V0."""
    tab, dt = entropy_table()
    # Uniform grid over V0. On each interval, use the adverse endpoint
    # separately for each sign of X. The tables retain positive prefixes.
    dx, stop, dv = S//5000, 23*S//100, S//1000
    assert 2/exp_lower(k*Q(23, 100)**2/2) < Q(4, 10**9)
    nx = stop//dx
    gx = []
    for i in range(nx):
        lo, hi = i*dx, (i+1)*dx
        wt = mass(k, lo, hi)
        gx.append((lo, hi, wt))
    tails = [0]*(nx+1)
    for i in range(nx-1, -1, -1):
        tails[i] = tails[i+1]+gx[i][2]
    assert nx*dx == stop
    result = {}
    mu = up(B/b0)
    et = down(eta)
    for t in range(300, 661):
        v = t*dv
        neg = 0
        pos = [0]
        for lo, hi, wt in gx:
            # Dropping sqrt(1-X^2)*sqrt(1-Z^2)<=1 enlarges p
            # where the numerator is positive. For a negative numerator
            # simply charge 2 log(2)+2.409 < 4.
            ii = (et*S+v*lo)//(mu*dt)
            neg += tab[min(ii, len(tab)-1)]*wt
            ii = (et*S-v*hi)//(mu*dt)
            fee = 4*S if ii < 0 else tab[min(ii, len(tab)-1)]
            pos.append(pos[-1]+fee*wt)
        result[t] = (neg, pos)
    return result, dx, dv, tails


def charge():
    tables, dx, dv, tails = row_tables()
    lam_lo, lam_hi, mu_lo, mu_hi = down(a/b1), up(a/b0), down(B/b1), up(B/b0)
    l0, l1, m0, m1 = down(L0), up(L1), down(M0), up(M1)
    g, r, b, delt, delt1 = down(G0), up(r1), up(b1), down(delta), up(delta)
    tau, tt = down(tau0), up(tau1)
    dd, bb = up(D1), up((bp1-D0*L0)/ell)
    cc = down(c)
    assert cc == up(c)
    step = S//1000
    zs = [(z, z+step, mass(n, z, z+step))
          for z in range(-16*S//100, 16*S//100, step)]
    weighted = 0
    for x in range(-22*S//100, 22*S//100, step):
        pr = mass(k+1, x, x+step)
        lo, hi = (S+x)//2, (S+x+step)//2
        u0, u1 = isqrt(lo*S), isqrt(hi*S)+1
        y0, y1 = isqrt((S-hi)*S), isqrt((S-lo)*S)+1
        length0, length1 = cc*u0//S, mul(cc, u1)
        # Known hits on X>delta/U. Charge the boundary bin both ways.
        end = ceil(delt1*S, dx*u0)
        first = delt*S//(dx*u1)
        assert 0 <= first <= end < len(tails)
        known = tails[first]*191*S//100
        for z, zh, pz in zs:
            t0 = (z*(y0 if z >= 0 else y1))//S
            t1 = ceil(zh*(y1 if zh >= 0 else y0), S)
            v0 = (l0*u0+(m0 if t0 >= 0 else m1)*t0)//S
            v1 = ceil(l1*u1+(m1 if t1 >= 0 else m0)*t1, S)
            w0 = (lam_lo*u0+(mu_lo if t0 >= 0 else mu_hi)*t0)//S
            w1 = ceil(lam_hi*u1+(mu_hi if t1 >= 0 else mu_lo)*t1, S)
            assert 0 < w0 < w1 and 0 < v0 < v1 <= 64*S//100 and u0*S >= l1*v1
            assert l0*S >= v1*u1
            f0, f1 = isqrt(S*S-v1*v1), isqrt(S*S-v0*v0)+1
            assert f0 >= 76*S//100
            zmin = v0*(g*u0//S-r)//S-mul(b, f1)
            assert g*u0//S > r
            h0 = S-mul(tt, tt)-ceil(tt*max(0, bb+mul(tt, length1)-zmin), length0)
            h1 = S-ceil(59*S*m1*m1, 100*f0*f0)
            assert h0 > 0 and h1 > 0 and v0 > tt
            curvature = S//4+3*h0*h1//(4*S)
            linear = (ceil(3*length1*(ceil(v1*S, f0)-tau), 4*S)
                      +ceil(dd*(l1*S-v0*u0), f0*f0))
            W = ceil(2*m1*m1*linear*linear, curvature*S*S)
            costs = (tables[w0//dv][0]+tables[ceil(w1, dv)][1][end]
                     +known+16*S*S//10**9)
            weighted += pr*pz*W*costs
    return Q(weighted*k, S**5*N)/alpha


def certificate():
    L = base()
    penalty = charge()
    surcharge = 2*ell*b2*eps_p+20*eps
    total = L-penalty-surcharge
    return dict(base=L, posterior=penalty, exceptional=surcharge, gap=total)


if __name__ == '__main__':
    result = certificate()
    for key, val in result.items():
        print(f'{key} {float(val):.12f}')
    assert result['base'] > Q('1.03087872')
    assert result['posterior'] < Q('.000966663')
    assert result['exceptional'] < Q('.000001327')
    assert result['gap'] > Q('1.02991')
