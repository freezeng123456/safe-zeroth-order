"""Rational checks for two smooth cones and the 64-site cap bound."""
from fractions import Fraction as Q
from math import factorial as fac

D = Q(".02592")
delta2 = Q(".02")**2 / 128
l, b, k = Q(".4645"), Q("1.035"), Q(".115")
C = 1/(k+b)
M = Q(3,2)/(1+k*k)
m = Q(3,2)/(1+b*b)
assert 0 < k < l < b and b*l < 1 and C*l < 3

y, w = l/(1+k*l), l/(1-k*l)
a = m*((1-b*l)/(1+k*l))**2
c = m*((1+b*l)/(1-k*l))**2
u, v = (C-y)/(2*a), (C+w)/(2*c)
z0 = (y+2*M*k)/(2*(M-a))
B = (y+2*M*k)**2/(4*(M-a)) - M*k*k
A = M*k*k+(w-2*M*k)**2/(4*(c-M))
assert 0 < a < M < c and k < z0 < v < u
assert M*(z0-k)**2 == a*z0**2+y*z0-B
assert 2*M*(z0-k) == 2*a*z0+y < C
assert 2*a*u+y == 2*c*v-w == C
assert a*u*u+y*u == C*u-C*C/(4*m)
assert c*v*v-w*v == C*v-C*C/(4*m)
assert A >= w*w/(4*c) and A+B >= (w+y)**2/(4*(c-a))
assert A > 0 and B > 0
assert (D*(A+B))**2 < 4*delta2 and (D*(A-B))**2 < delta2
p = l*l/(1+l*l)
# Two-sided, 64 sites, uses pi > 3.14159.
bound = 128*Q(4**63*fac(63)**2,fac(126))*Q(100000,314159)*(1-p)**63/(127*l)
assert bound < Q(".000044")
print("p",float(p),"64-site probability <",float(bound))
print("transition points",*[float(t) for t in (k,z0,v,u)])
print("A B",float(A),float(B),"stationary shift",float(D*(A-B)))
print("max discrepancy",float(D*(A+B)),"absolute saving <",float(D*bound))

# Simultaneously fitting tilted alternatives under per-run safety.
step = Q(1,4)
assert b-step/C > 0
ellmax = l/(1-(1-k*l)*step)
assert ellmax < b and k*ellmax < 1 and C*ellmax < 3
assert 0 < y < C and w > y
spread = step*w*C/(8*m*(1-y/C))
assert (2*D*spread)**2 < 4*delta2
# Upper staircase for the layer-cake integral, rounded outward per term.
def tail(r):
    return 128*Q(4**63*fac(63)**2,fac(126))*Q(100000,314159)/(127*r*(1+r*r)**63)

n = 1000
prec = 10**14
upper = 0
for i in range(n):
    t = step*i/n
    ell = l/(1-(1-k*l)*t)
    upper += int(prec*tail(ell))+1
mean = Q(upper,n*prec)
assert mean < Q(".0000073")
print("max slope",float(ellmax),"spread",float(2*D*spread))
print("per-run safety, mean savings / D <",float(mean),"absolute <",float(D*mean))
