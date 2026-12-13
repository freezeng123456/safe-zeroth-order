"""Exact rational checks of the finite no-crossover envelope, see README.md."""
from fractions import Fraction as Q
def sq(x):return x*x
D=Q('.00648')
L=Q('.06')
C=Q('.000305')
h=Q('.005844')
B=Q('3.92')
cut=Q('3.7')
c=Q('.02')
R=Q('.63')
a=1/Q('2.55')-Q('.25')
b=(1/Q('2.55')+Q('.25'))/2
w0=Q('.45')
lo=456
r=lo//2-3
lam=[Q(1),Q('2.35')]
v=[1,Q('-.21')]
F=[B-t for t in lam]
scale2=2*D/sum(t*x*x for t,x in zip(lam,v))
g2=[scale2*sq(t*x) for t,x in zip(lam,v)]
G=sum(g2)
T=sum(t*t for t in F)
H=sum(gi/fi for gi,fi in zip(g2,F))
assert sum(F)<=Q('.02')*r and H<h
assert (B-1)*h<1
# The radius cap is inactive and K_asym >= K_sym for lambda <= cut.
u=Q(29,30)
v=1-u
assert sq(8*c/(3*u*v))<lo
assert sq((4-cut)*u*u+(cut-1)*v*v)>sq(Q('1.5'))*u*v
# For larger ray curvature, maximum gain cannot exceed X/(2*cut).
assert (L+1/(2*cut))*(B-cut)*h<C
# K_sym <= (1 - w0)*sqrt(C/L).
assert sq(Q('1.5')*c)<lo*sq(sq(1-w0)*C/L)
for w in [1,w0]:
    p2=a*b*w*w/h
    p1=a*w*(1-b*w*B)-L
    assert p2>0 and p1*p1<4*p2*C
    print('w',w,'minimum quadratic slack',float(C-p1*p1/(4*p2)))
print('G, tr F^2, H',float(G),float(T),float(H))
for d in [456,512,4096,8348,16384]:
    p=Q(d//2-3,d)
    bound=L*p*G*G/(G+sq(c/R)+R*R*T/(2*d))-C
    assert bound>0
    print(d,'expected gap advantage at least',float(bound))
