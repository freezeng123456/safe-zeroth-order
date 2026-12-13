"""Exact lower bounds for a simplex and a certified ray on two nonlinear families."""
from fractions import Fraction as Q
from math import isqrt
from family_check import tail
F = Q
def lowerroot(x):
    scale=10**12
    return F(isqrt(scale**2*x.numerator//x.denominator),scale)
def coord(z):
    return tail((1+z)/2,63,63)
T=F('1.0001')
D=F('.02592')
gamma2=2*D
delta2=F('.02')**2/128
noise=F('.007765')
R=F('.999999')
assert delta2<noise**2*gamma2*R**2
cap=F('.38')
a=F('1.25')
A=F('1.1')
k=F('.75')
C=F(20,23)
b=F('1.035')
l=F('.4645')
h=F('.115')
assert (b+h)*C==1 and 1-C*h==F('.9')
g=lowerroot(1-cap**2)
slope=a-A*cap/g
assert slope>F('.798') and abs(a*cap)+A<=F('1.575')
r1=A/3+F('.3344')/(A-k)
m=3/(2*(1+b*b))
y=l/(1+h*l)
c=m*((1-b*l)/(1+h*l))**2
transition=(C-y)/(2*c)
assert cap/g<l and R**2*(g-h*cap)**2>gamma2*max(transition,r1)**2
E=F('.08')
assert 61*(noise+(1-1/T)*F('1.575'))**2 < E**2*slope**2
t=F('.72')
assert t*a==1-C*h
res=F('.167')
assert C/(1+g)-A*t*t/2<res and A*t*t/(1+g)<C/2
eq=F('.16')
assert (F('7.811')**2>61 and
    F('7.811')*(noise+(1-1/T)*F('1.575'))+res*cap < eq*slope)
assert F('.56')-(eq/t)**2>F('.71')**2
print('lower slope, transition thresholds',float(slope),float(r1),float(transition))
print('shell error <',float(E),'scored cone error <',float(eq))
# Use a rank-60 subspace in the Haar frame. On each row event p>=p0
# a lower bound on -X is sufficient. Take disjoint ranges of the rank-60 norm.
rows=[('.54','.18'),('.56','.15'),('.59','.115'),('.62','.078'),('.65','.035'),('.68','0')]
U=F('.83')
cos=F('.994')
assert 1-E**2/F(rows[0][0])>=cos**2
mass=0
for i,(p0,x) in enumerate(rows):
    p=F(p0)
    q=F(x)
    # concavity: the positive terms are bounded by their smaller endpoint
    # after freezing the angle loss at the left endpoint
    score=cos*min(F('.8'),F('.8')*lowerroot(p)+F('.6')*q*lowerroot(1-p))-F('.6')*U*E/lowerroot(p)
    prob=tail(p,30,34)-(tail(F(rows[i+1][0]),30,34) if i+1<len(rows) else 0)
    add=prob*(coord(q)-tail(U**2,30,33))
    mass+=add
    print(p0,x,'cos >=',float(score),'bin >=',float(add))
    assert score>F('.6')
cost=248*coord(cap)
shell=mass-cost
cone=tail(F('.56'),30,34)-cost/2
print('bad site cost <=',float(cost),'shell >=',float(shell),'cone >=',float(cone))
assert shell>F('.00548') and cone>F('.071')
win=min(shell,cone)*F('.01726')
print('fraction saved from D >=', float(min(win,1-T**(-2))))
assert min(win,1-T**(-2))>F('.000044')>F('.0000073')
