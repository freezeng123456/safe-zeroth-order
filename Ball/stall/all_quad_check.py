"""Rational certificate for the all-quadratic safe comparison. Python standard library."""
from fractions import Fraction as Q
from math import factorial
D, gap, delta = Q(".00648"),Q(".006479"),Q(".00176777")
assert delta**2>Q(".02")**2/128
p0,p1 = Q(".72"),Q(".724")
a,b = Q(".052"),Q(".090")
P=Q(".712")
E=31*delta**2/(2*gap)
assert p0-E>P and E/p0 < Q(".103")**2
assert 1-E/p0 > Q(".99")**2 and Q(".21")**2*(1-p1)*Q(".99")**2 > Q(".103")**2
# Compare q with the worst allowable chord penalty by AM-GM.
q2=2*gap*P
C=(4*delta+Q(3,2)*b*b)/(a+b)+(b-a)*P/2
K=2*(b-a)*P
margin=Q(".001")
assert q2>Q(".096")**2
assert 27*q2*K>4*(C+margin)**3
assert a<b<1
# Density of Beta(15.5,48.5) decreases throughout the integration interval.
assert 29*(1-p0)<95*p0
assert Q(".85")**2<p1 and Q(".525")**2<1-p1
norm=Q(4**63*factorial(63)*factorial(15)*factorial(48)*7,
       22*factorial(30)*factorial(96))
mass=(p1-p0)*norm*p1**14*Q(".85")*(1-p1)**47*Q(".525")
assert mass>Q("3.3e-16")
# A coordinate on the sphere in R^127 has density proportional to (1-x^2)^62.
kappa=Q(factorial(125),2**125*factorial(62)**2)
lat=Q(".03")*kappa*(1-Q(".24")**2)**62
assert lat>Q(".003")
gain=mass*lat*Q(".096")*margin/8
assert D-gap > gain > Q("1.18e-23") > Q("2.52e-26")
print('pilot projection probability >',float(mass),'orientation probability >',float(lat))
print('AM-GM slack',float(27*q2*K-4*(C+margin)**3))
print('worst expected saving from D >',float(gain),'vs fixed < 2.52e-26')

