"""Exact rational inequalities for the finite nonparametric comparison in band.md."""
from fractions import Fraction as Q
from math import factorial
d,n=128,62
D=Q('.00648'); G=Q('.18')
assert G**2==5*D
delta2=Q('.02')**2/d
dhi=Q('.00176777')
assert dhi**2>delta2
t=Q('.40457')
assert (t*G)**4<9*delta2
v=1-t*t
s=Q('.91451')
assert s*s>v
pi0=Q('3.14159')
def atan_partial(n,x):
    return sum((-1)**i*x**(2*i+1)/(2*i+1) for i in range(n))
assert 16*atan_partial(6,Q(1,5))-4*atan_partial(3,Q(1,239))>pi0
c=4**63*factorial(63)**2/(pi0*factorial(126))
p=2*c*v**63*s/(127*t)*(1-v/(129*t*t)+3*v*v/(129*131*t**4))
fail=p*2080
assert fail<Q('.00413')
fixed=D*(1-fail)
assert fixed>Q('.006453')
mu=Q('2.45');L=Q('2.55')
R=Q('.63')
s0=Q('11.2694')
assert s0*s0<127
mse=61*(Q('.05')*R/s0+dhi/R)**2
# h^2=8δ/3 means 2δ/h=.75 h, so b=(.75+.75+.025)h.
bias2=Q('1.525')**2*Q(8,3)*dhi
rho=Q(61,128)
adapt=D-max(0,2*mu*rho*D-mse-bias2)/(2*L)
assert adapt<Q('.006038') and L>2 and mu*rho<L
assert fixed-adapt>Q('.000415')
print('fixed failure upper',float(fail),'fixed worst gap lower',float(fixed))
print('mse upper',float(mse),'squared correction upper',float(bias2))
print('adaptive worst gap upper',float(adapt),'fraction saved vs D',float(1-adapt/D))
print('strict margin lower',float(fixed-adapt))
