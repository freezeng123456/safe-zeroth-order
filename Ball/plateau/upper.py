"""Rational bounds for upper.md. Standard library only."""
from fractions import Fraction as Q
from math import isqrt

def up(x):
    x=Q(x)
    scale=10**15
    return Q(1+isqrt((x.numerator*scale*scale)//x.denominator),scale)

def expbound(x):
    n=16384
    return (1+Q(x)/n)**(-n)

def check():
    d=20000
    b,w,g,h,L,M,D,c=[Q(x) for x in ('.006','.03','.18','.04','.72','.61','.37','.00001')]
    J=4/w**2
    # Event tails. KL(.16995 || .14) > .00317 by curvature.
    tail=expbound(Q('31.7'))+2*expbound(Q('24.5'))+2*expbound(Q(31))+2*(2+Q('.33')*d)*expbound(36)
    assert tail < Q('6e-11')
    # Signal estimates
    perr=Q('.4')*up(Q('.17'))/Q('.08988')
    noise=Q('.4')/141
    trig=Q('.25')*perr/Q('.37')
    move=Q('.36')*perr/Q('.37')
    full=move/Q('.374')
    assert full<Q('4.82')
    assert perr<Q('1.84') and trig<Q('1.25') and move<Q('1.8')
    assert Q('.36')**2/Q('.37')**2+g*g+h*h<1
    assert Q('.003')+trig*c < Q('.0031')
    assert 2*(L*Q('.0031')+noise*c)<Q('.00678')
    dp=(L*perr,L*(trig+noise/Q('.6'))/Q('.05'),
        (L*move+Q('.011')*full+noise)/g,
        Q('.6')*full*up(2*D)+Q('.4')*up(Q('.33'))/h)
    caps=[Q(x) for x in ('1.34','18.2','7.6','8.3')]
    assert all(x<y for x,y in zip(dp,caps)) and sum(x*x for x in caps)<22**2
    sig=up(Q('.96')/(d-1))
    def hinge2(s,v=Q('.009')):
        return up(3)*s*s/(4*v*Q('.024'))
    def hinge1(s,v):
        return Q(27,256)*3*s**4/(v**3*Q('.024'))
    ev=sig/g+Q('.3')*h*h/(g*b)*up(8)/d
    eq=M*(hinge2(sig)+J/2*up(3)*g*g/d+J*g*sig/141)+Q('.3')*h/b*up(Q('.33')*8/d)
    E=up(ev*ev+eq*eq)
    assert ev<Q('.039') and eq<Q('.110') and E<Q('.117')
    q=up(Q(1,4*(d-1)))
    s=L*q
    t2=L*up(Q(1,2*d))+b*q
    t4=up(up(3))*t2
    z4=up(up(3))*s+b*D
    m=J*t4*z4
    A=J/2*t2*t2
    tail1=hinge1(s,Q('.009')-D*b)
    B=J/2*t4*t4
    tail2=hinge2(s,Q('.009')-D*b)
    F=D*(A+tail1)+q*m
    K=M*(m+B+tail2)
    assert m<Q('.119') and F<Q('.012') and K<Q('.114')
    grads=(Q('.533'),Q('.015'),Q('.015'),Q('.114'))
    assert up(Q('.17'))+m<grads[0] and up(Q(1,d))+Q('.06')*m<grads[1]
    for eps,target in [(Q(0),Q('.250')),(c,Q('.230'))]:
        excess=Q('.012')+Q('.0132')+sum(i*j for i,j in zip(caps,grads))*eps/b
        excess+=Q('.8')*(Q('.117')+22*eps/b)**2
        gain=Q('.3299')-2*excess-8*Q('6e-11')/b**2
        assert gain>target
        print("c",float(eps),"gain >=",float(gain),">",float(target))

if __name__=='__main__':check()
