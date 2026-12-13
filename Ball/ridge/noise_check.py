"""Exact arithmetic for h=1.5, A=.233, B=.541, d=128 with c=.02."""
from fractions import Fraction as Q
from math import comb
h=Q('1.5')
A=Q('.233')
E=A+Q(1,6)
B=Q('.541')
C=h+3*B
rho=Q('.90')
sigma=Q('.92')
D=Q('.02079')
delta=Q('.00177')
delta2=Q('.02')**2/128
def phiA(x):return Q(3,2)*(max(x-A,0)**2-max(x-E,0)**2)
def phiB(x):return Q(3,2)*max(x-B,0)**2
def inc(x,a,b):
    return Q(sum(comb(a+b-1,j)*x.numerator**j*(x.denominator-x.numerator)**(a+b-1-j) for j in range(a,a+b)),x.denominator**(a+b-1))
def cap128(x):
    return Q(4**63,3*comb(126,63))*(1-x*x)**63/(127*x)
def upper():
    assert D**2>4*delta2*63/(rho*h)**2 and delta*delta>delta2
    # Two possible tails in pilot length, one in relative coordinates.
    lo=Q('.503');hi=Q('.86');z=Q('.625')
    cap63=Q(4**31,3*comb(62,31))*(1-z*z)**30/(61*z)
    rare=inc(lo**2,31,33)+inc(1-hi**2,32,32)+63*cap63
    def bias(m):return phiA(z*rho*m)/(z*rho*h)
    def J(T):return T/2-(A/2+Q(1,24)+4*delta)/sigma-Q('2.5')*D-phiB(sigma*(T-D))/sigma
    assert sigma*(hi-2*D-bias(hi))<B+Q(1,6)
    margin=min(J(m-D-bias(m))-bias(m) for m in (lo,hi))
    margin=min(margin,*(J(m+D)-bias(m) for m in (lo,hi)))
    assert margin>Q('.0028')
    # Solvers return collinear z or zero. A loss never exceeds 1.4.
    assert Q(1)+Q('1.5')*D+Q('1.5')*(E+Q('1.5')*D)**2<Q('1.4')
    # RMS pilot bias, using pi>3 and sphere-density log concavity.
    tau=A/rho
    dens=Q(4**63,3*comb(126,63))*(1-tau*tau)**62
    var=63*rho**2*24*dens/(125*tau/(1-tau*tau))**5
    eps=Q('.00125')
    assert var<eps**2
    # Truncated quadratic expectation via linear upper envelope for sqrt.
    u=E+D*Q('.3')
    v=1-D/Q('1.2')
    second=u*u*inc(u/v,31,33)-2*u*v*Q(31,64)*inc(u/v,32,33)+v*v*Q(31*32,64*65)*inc(u/v,33,33)
    root=Q('.01373')
    assert second<root**2
    UA=Q(65,256)+(D+eps)**2/2+Q('1.5')*(root+eps)**2+Q('1.4')*rare
    # Profile B optimum under full square, geometric expansion about p=.5.
    # (1-p)/(1+3p) = (4/(1+3p)-1)/3.
    def raw(k):
        x=Q(1)
        for j in range(k):x*=Q(63+2*j,128+2*j)
        return x
    def moment(k):return sum(comb(k,j)*(-Q(1,2))**(k-j)*raw(j) for j in range(k+1))
    n=8
    recip=Q(2,5)*sum((-Q(6,5))**j*moment(j) for j in range(n))+Q(6,5)**n*moment(n)
    baseline=C*C/24*(4*recip-1)
    assert baseline<Q('.253746')
    # E conditional error if p>=1/4 and supplement for smaller p.
    scale=C*C*D*D/2*(1+Q('1.5')*D)**2
    penalty=scale*((1+3*(Q(1,2)-D)**2)**(-2)+inc(Q(1,4),31,33))
    assert C*C<12
    UB=baseline+penalty+8*63*cap128(B/rho)
    print('rare',float(rare),'detector',float(margin),'rms bias squared',float(var),'B baseline',float(baseline))
    print('upper A',float(UA),'upper B',float(UB))
    return max(UA,UB)

def lower(N=8192):
    prior=Q('.365')
    tau=Q('.2815')
    assert phiA(tau)**2<=4*delta2 and tau<B
    def value(p,q):
        g=h*h/2-Q(3,8)*(h-B)**2
        m=1+q*(h-1)
        return (1-q)/2+q*g-p*m*m/2+Q('1.5')*q*max(0,m*p-B)**2/(1+3*q*p)
    rate=Q(4**31,3*comb(62,31))*64/(63*tau)
    last=0;total=0;scale=10**14
    for j in range(1,N+1):
        p=Q(j,N)
        raw=sum(comb(63,i)*j**i*(N-j)**(63-i) for i in range(32,64))
        # y>=sqrt(p). Sphere in the granted plane has dimension 64.
        y=(p+Q('.49'))/Q('1.4')
        prob=min(Q(1),rate*y*max(0,1-tau*tau/p)**31)
        m=value(p,prior)
        z=(1-prior)*value(p,Q(0))+prior*value(p,Q(1))
        assert z<=m
        total+=(raw-last)*((scale*(m-prob*(m-z)))//1)
        last=raw
    assert last==N**63
    result=Q(total,last*scale)
    print('fixed lower',float(result))
    return result
if __name__=='__main__':
    assert __debug__
    U,L=upper(),lower()
    print('margin',float(L-U))
    assert U<Q('.2546') and L>Q('.2548')
