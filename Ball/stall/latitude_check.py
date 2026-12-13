"""Exact primal and dual bounds for the two-probe latitude problem."""
from fractions import Fraction as Q
from math import comb
def eq(p,a,b,t,s,c,w):
    p,a,b,t,s,c,w=map(Q,[p,a,b,t,s,c,w])
    # x=(-a,ha), y=(b,hb), h^2=(1-p)/p, star=(1,0).
    H=(1-p)/p
    m=1-t
    assert a>0 and b>0 and 0<t<1 and w>m
    # Minimize quadratically over x and y gradients and the axial gradient at 0.
    # After elimination of gradient at x, coefficients on grad_y, grad_0.
    l1=m-t*a-b
    l2=w-m-m*a
    U=1-t*t; V=w-m*m; C=-t*m
    det=U*V-C*C
    assert U>0 and det>0
    cost=(V*l1*l1+U*l2*l2-2*C*l1*l2)/det+H*(t*a-b)**2/U
    slack=a+b-Q(3,2)*a*a/p-Q(3,2)*cost-w/2
    assert slack>0
    # Matching nonlinear construction
    assert 0<s<3 and 0<c<1
    E=Q(1,2)+s-s*s/6
    J=3*H/(1+c*c*H)
    v=c*(1-s/3)
    assert 3/p>J*(1-c)**2
    u=(1+s-J*(1-c)*v)/(3/p-J*(1-c)**2)
    assert u*(1-c)>v
    A=(1+s)*u-Q(3,2)*u*u/p+J*((1-c)*u-v)**2/2
    B=(1+s)*v/(1+c)+(1+s)**2/(2*J*(1+c)**2)
    upper=(A+B)/E
    assert w<=upper<w+Q('1e-8')
    print('p',p,'lower',float(w),'upper',float(upper),'dual slack',float(slack))
    return p,w,upper
eq(".5",".2531792906",".3723938147",".5072630163",".0538823218",".0694166654",".62557311")
p,lo,upper=eq(".7052",".2903251131",".8008597543",".165089533",".0954058651",".1284521923","1.09118487")
_,w,hi=eq(".7055",".2903401233",".8018618196",".1643290474",".0956547698",".1288005263","1.09220195")
eq(".75",".2950015395",".9639822582",".0412959555",".1486975874",".2048106263","1.25898381")
D=Q(".00648");delta2=Q(".02")**2/128
assert (D*upper)**2 < 16*delta2 < (D*w)**2
assert (D*w-Q(".0000063"))**2>16*delta2
def tail(x,a=32,b=32):
    return sum(comb(a+b-1,j)*x**j*(1-x)**(a+b-1-j) for j in range(a))
print('P[B(32,32)>.7052]',float(tail(p)),'gain upper',float(D*tail(p)))
assert tail(p)<Q(".00032")

