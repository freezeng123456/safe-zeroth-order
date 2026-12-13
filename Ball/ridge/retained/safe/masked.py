"""Lower bound against every one-batch method at c >= .005. All rationals."""
from fractions import Fraction as Q
from math import comb,isqrt,factorial
def coeff(a):
    n=2*a-1
    return [comb(n,j) for j in range(a,n+1)]
def cdf(x,coef):
    n=2*len(coef)-1
    u,v=x.numerator,x.denominator-x.numerator
    return Q(sum(t*u**j*v**(n-j) for j,t in enumerate(coef,len(coef))),x.denominator**n)
def lower(N=32768):
    prior=Q('.358')
    tau=Q(".2572")
    assert (Q("1.5")*(tau-Q(".233"))**2)**2<=4*Q(".005")**2/128
    C=Q(4**31,comb(62,31))/Q('3.14159')
    factor=64*C*2**61*Q(factorial(30)**2,factorial(61))
    c31,c32=coeff(31),coeff(32)
    def value(p,q):
        # Relax A to unit curvature, retain B
        m=1+q/2
        return (1-q)/2+Q('.780119625')*q-p*m*m/2+Q('1.5')*q*max(0,m*p-Q('.541'))**2/(1+3*q*p)
    def hit(p):
        if p<=tau**2:return Q(0)
        ratio=tau**2/p
        den=10**7
        t=Q(isqrt((den*den*ratio)//1),den)
        return min(1,factor*(1-t*t/2)*cdf((1-t)/2,c31))
    last=0
    scale=10**15
    total=0
    for i in range(1,N+1):
        p=Q(i,N)
        H=hit(p)
        lo=(1-H)*value(p,prior)+H*((1-prior)*value(p,Q(0))+prior*value(p,Q(1)))
        prob=cdf(p,c32)
        total+=(prob-last)*((scale*lo)//1)
        last=prob
    assert last==1
    return total/scale
if __name__=='__main__':
    val=lower()
    print('fixed lower at c >= .005',float(val))
    assert val>Q('.25458')

