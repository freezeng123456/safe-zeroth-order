"""Finite separation, exact arithmetic. No random experiment needed."""
from fractions import Fraction as F
from math import factorial
from extrapolate_check import certified_block

d=2**18
k=d//2
j=d//4-1
eta=F(1,64)
h=F(1,10000)
c=F(1,10**8)

# Batch lower. 1/sqrt(105) bracket.
l=F('0.09759000729485')
u=F('0.09759000729486')
assert 105*l*l<1<105*u*u
assert 4*u+eta<25*l/3
a=4*u+eta
b=32*u-2*eta
assert 32*l-2*eta>0
# Sphere coordinate tail by Gaussian representation and one-sided Gaussian Chernoff.
# Factor 2 for two tails. exp(-x) <= 1 / sum_{m=0}^{100} x^m/m!
def upper(x):
    return 1/sum(x**m/factorial(m) for m in range(101))
cap=2*k*upper((d-1)*eta**2/2)
var=F(4,9*(d-k))+F(5,9*(d-1))
low=2-F(3,2)*(a*a+var)-b*b*(F(3,40)+F(9,128*(d+2)))-8*cap
assert low>F('1.03588')
print('Batch lower',float(low),'failure mass at most',float(cap))

# Rank j at both stages. Clamp only in the actual algorithm.
r=F(j,d); v=F(j,d-j)
S2,b2,lam2=certified_block(v,F(0))
S,b1,lam1=certified_block(r,S2)
assert F('1.21')<b1<F('1.212') and F('1.13')<b2<F('1.132')
assert F(1)-b1/4<F('.70') and b1-1<F('.70')
z1=b1*b1*F('.29')
assert F('.70')**2*F('.29')<F('.21')
assert F('.89')**2>F('.79')
z2=z1+b2*b2*F('.38')*(F(5,8)*F('.89')+F(3,8))**2
assert z2<F('.96')**2
assert F('.96')**2+h*h<1
w=F('.039')
assert F('.21')+w<=r<=F('.29')-w and v+w<F('.38')
bad=6*upper((d-j)*w*w)
# Frame sizes b=d/4. Noise contribution uses original d in both blocks.
assert F(d,4*(d-j-1))<=F('.58')**2
err=(F(3,2)*F('.58')*h+c/(2*h))/4
penalty=8*((1+b2)*b1+b2)*err
top=2*(1-S)+8*bad+penalty
print('Ideal upper',float(2*(1-S)),'bad event bound',float(bad))
print('Value transfer error',float(penalty),'adaptive upper',float(top))
assert top<F('1.0321') and low-top>F('.00378')
print('Verified for every 0 <= c <= 1e-8, including uncertain origin')

# Same dimension and total budget, more batches, larger c.
# Directly use the uniform rounded envelope, so no dense matrices are required.
n=186
bmin=k//n
H=F(bmin,bmin-1)*F(d,d-2)
U=F('1.021518544')+F(2*n+1,d)+F('.263')/n
p=4*upper(F(d,1260))
c2=F('.00001')
z1,z2=F('1.01218'),F('.00448')
assert z1*z1>U+8*p and z2*z2>2*H*c2
assert (z1+z2)**2<F('1.034')<low
print('Uniform 186-block upper at c <= 1e-5',float((z1+z2)**2))
