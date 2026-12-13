from fractions import Fraction as Q
D=Q('.02592')
T=Q('1.0001')
m=Q('.60')
A=m/3
B=A/(1-m*m)
lam=m*B
theta=4*lam*B/(A+B+3*lam*B)
target=Q('.00043')
required=Q('.0000073')
guarantee=Q('.01726')*target
assert guarantee==Q('.0000074218') and guarantee>required
assert 1-1/T**2>Q('.00019')>guarantee
assert 2*D*(B/T)**2<1 and 0<A<B
print('theta',theta,'window',float(D/T**2),float(D))
print('conditional target would save',float(guarantee),'fixed upper',float(required))
print('lower gaps saved from ceiling at least',float(1-1/T**2))
